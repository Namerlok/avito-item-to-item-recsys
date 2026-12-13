"""Аудит всей выдачи, макроусреднение по запросам и диагностика B01."""

import polars as pl

from .eligibility import eligible_rows, query_capacity
from .metrics import score_query
from .storage import parquet, record, write_json


def validate_predictions(con, k, batches):
    """Проверяет все строки, включая запросы с пустым множеством целей."""
    ids = record(con, """SELECT count(*) n,count(DISTINCT request_id) unique_ids,
        (SELECT count(*) FROM (FROM requests ANTI JOIN predictions USING(request_id))) missing,
        (SELECT count(*) FROM (FROM predictions ANTI JOIN requests USING(request_id))) extra
        FROM predictions""")
    if ids["n"] != ids["unique_ids"] or ids["missing"] or ids["extra"]:
        raise ValueError(f"Дубли, отсутствующие или лишние запросы: {ids}")
    query_capacity(con)
    bad = con.execute(f"""SELECT count(*) FROM predictions p JOIN capacity c USING(request_id)
        WHERE item_ids IS NULL OR len(item_ids)<>least({k},available)
          OR len(list_distinct(item_ids))<>len(item_ids)""").fetchone()[0]
    if bad:
        raise ValueError(f"Некорректная длина, NULL или повтор в {bad} списках")
    # Узкая проекция каталога включает только реально выведенные ID.
    con.execute("""CREATE OR REPLACE TEMP TABLE used_catalog AS SELECT s.* FROM snapshot s
        SEMI JOIN (SELECT DISTINCT unnest(item_ids) AS item_id FROM predictions) p USING(item_id)""")
    total = 0
    for index in range(batches):
        con.execute(f"""CREATE OR REPLACE TEMP TABLE entries AS
            SELECT request_id,unnest(item_ids) item_id,generate_subscripts(item_ids,1) pos
            FROM predictions WHERE hash(request_id)%{batches}={index}""")
        allowed = eligible_rows("entries", "p.request_id,p.pos,p.item_id,s.view_count", "used_catalog")
        result = record(con, f"""WITH valid AS ({allowed}), ordered AS (
            SELECT *,lag(view_count) OVER w prev_score, lag(item_id) OVER w prev_item
            FROM valid WINDOW w AS (PARTITION BY request_id ORDER BY pos))
            SELECT count(*) n,(SELECT count(*) FROM entries) expected,
            count_if(view_count>prev_score OR (view_count=prev_score AND item_id<prev_item)) bad_order
            FROM ordered""")
        if result["n"] != result["expected"]:
            raise ValueError("Недопустимый кандидат")
        if result["bad_order"]:
            raise ValueError("Нарушен порядок B01")
        total += result["n"]
    return total


def interval(column, edges):
    bounds = [0, *edges]
    expr = pl.lit(f"{bounds[-1]}+")
    for low, high in reversed(list(zip(bounds, edges))):
        expr = pl.when(pl.col(column)<high).then(pl.lit(f"{low}–{high-1}")).otherwise(expr)
    return expr


def evaluate(con, prediction_path, out, cfg):
    top, k = cfg["ranking_k"], cfg["candidate_k"]
    parquet(con, "predictions", prediction_path)
    total = validate_predictions(con, k, cfg["batches"])
    counts = record(con, f"""SELECT count(*) requests, count_if(len(item_ids)>={top}) full_top,
        count_if(len(item_ids)={k}) full_candidates,avg(len(item_ids)) mean_length,
        min(len(item_ids)) min_length,max(len(item_ids)) max_length,
        (SELECT count(*) FROM snapshot) catalog_items,(SELECT count(*) FROM used_catalog) unique_candidates,
        (SELECT count(DISTINCT i) FROM (SELECT unnest(item_ids[:{top}]) i FROM predictions)) unique_top
        FROM predictions""")
    counts.update(candidate_positions=total, catalog_coverage=counts["unique_candidates"]/counts["catalog_items"],
                  top_coverage=counts["unique_top"]/counts["catalog_items"])
    # Полная разметка определяет IDCG и Recall. В Python переходят только списки
    # непустых по разметке запросов, после проверки выдачи на всей совокупности.
    reader = con.sql("""SELECT p.request_id,p.item_ids,y.targets FROM predictions p
        JOIN (SELECT request_id,list(item_id) targets FROM labels GROUP BY request_id) y USING(request_id)
        ORDER BY p.request_id""").to_arrow_reader(512)
    rows = []
    for batch in reader:
        for row in batch.to_pylist():
            result = score_query(row["item_ids"], row["targets"], top, k)
            rows.append(dict(request_id=row["request_id"], **result))
    schema = {"request_id":pl.String, **{c:pl.Float64 for c in (
        "ndcg","recall_top","recall_candidates","hit_top","hit_candidates","oracle")}, "first_hit":pl.Int64}
    scored = pl.DataFrame(rows, schema=schema)
    requests = pl.from_arrow(con.sql("""SELECT q.request_id,q.user_id,q.microcat_id,q.past_events,
            c.group_size FROM requests q JOIN capacity c USING(request_id) ORDER BY q.request_id""").to_arrow_table())
    frame = (requests.join(scored,on="request_id",how="left")
             .with_columns(pl.col("ndcg").is_not_null().alias("positive"))
             .with_columns(pl.col("positive").any().over("user_id").alias("positive_user"),
                           interval("group_size",cfg["group_size_edges"]).alias("group_bin"),
                           interval("past_events",cfg["activity_edges"]).alias("activity_bin")))
    metrics = {"ndcg":f"NDCG@{top}", "recall_top":f"Recall@{top}", "recall_candidates":f"Recall@{k}",
               "hit_top":f"HitRate@{top}", "hit_candidates":f"HitRate@{k}", "oracle":f"OracleNDCG@{top}"}
    positive = frame.filter(pl.col("positive"))
    scores = []
    for scope, subset in (("positive",positive), ("all",frame),
                          ("positive_users",frame.filter(pl.col("positive_user")))):
        for key in metrics if scope=="positive" else ("ndcg","recall_candidates"):
            value = subset[key].fill_null(0).mean()
            scores.append(dict(scope=scope, metric=metrics[key], queries=subset.height, value=value))
    pl.DataFrame(scores).write_csv(out / "metrics.tsv", separator="\t")
    groups = []
    for col in ("microcat_id","group_bin","activity_bin"):
        grouped = frame.group_by(col).agg(pl.len().alias("queries"),pl.col("positive").sum().alias("positive_queries"),
                        pl.col("ndcg").mean().alias(metrics["ndcg"]),
                        pl.col("recall_candidates").mean().alias(metrics["recall_candidates"]))
        groups.append(grouped.rename({col:"segment"}).with_columns(pl.col("segment").cast(pl.String),
                                                                    pl.lit(col).alias("dimension")))
    pl.concat(groups).sort("dimension","segment").write_csv(out / "groups.tsv", separator="\t")
    first = frame.with_columns(pl.col("first_hit").fill_null(0))
    first.group_by("first_hit").agg(pl.len().alias("all_queries"),pl.col("positive").sum().alias("positive_queries")
        ).sort("first_hit").write_csv(out / "first_hit.tsv", separator="\t")
    counts.update(positive_queries=positive.height, positive_users=positive["user_id"].n_unique(),
                  positive_user_queries=frame["positive_user"].sum())
    write_json(out / "diagnostics.json", counts)
