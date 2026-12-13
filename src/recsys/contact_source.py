"""C03. Голосование источников и две политики фиксированного бюджета."""
from .eligibility import eligible_rows

FEATURES = ["rank_c03","vote_c03","direct_anchor_contact_edge","contact_support",
            "contact_seeds","max_strength","total_strength","max_norm"]
ORDERS = ("nab","norm","adjusted","strength")


def edges(con, mode, order, support):
    assert mode in ("A","B") and order in ORDERS and support in (1,2)
    # При фиксированном seed norm = adjusted / sqrt(na). Общий ключ исключает
    # расхождения из-за округления при равенстве двух математических оценок.
    key = "adjusted" if order=="norm" else order
    con.execute(f"""CREATE OR REPLACE TEMP TABLE neighbors03 AS
        SELECT seed,item_id,nab,norm,strength,row_number() OVER
            (PARTITION BY seed ORDER BY {key} DESC,nab DESC,item_id) pos
        FROM graph SEMI JOIN (SELECT seed FROM seeds WHERE slot=0 OR {mode=='B'}) s USING(seed)
        WHERE nab>={support} QUALIFY pos<=128""")


def evidence(con, mode, part=0, parts=1):
    con.execute(f"""CREATE OR REPLACE TEMP TABLE proposed AS
        SELECT request_id,slot,n.* FROM seeds s JOIN neighbors03 n USING(seed)
        WHERE hash(request_id)%{parts}={part} AND (slot=0 OR {mode=='B'})""")
    previous = con.execute("SELECT current_setting('disabled_optimizers')").fetchone()[0]
    con.execute("SET disabled_optimizers='join_order,build_side_probe_side'")
    try:
        con.execute("CREATE OR REPLACE TEMP TABLE allowed AS "+eligible_rows("proposed","p.*"))
    finally:
        con.execute("SET disabled_optimizers=?",[previous])
    return """WITH per_source AS (
        SELECT *,row_number() OVER(PARTITION BY request_id,slot ORDER BY pos) r FROM allowed),
        combined AS (SELECT request_id,item_id,
        fsum(if(slot=0,1.0,0.5)/(60+r) ORDER BY slot) vote_c03,
        bool_or(slot=0) direct_anchor_contact_edge,max(nab) contact_support,
        count(*)::UTINYINT contact_seeds,max(strength) max_strength,
        fsum(strength ORDER BY slot) total_strength,max(norm) max_norm
        FROM per_source GROUP BY request_id,item_id)
        SELECT *,row_number() OVER(PARTITION BY request_id
            ORDER BY vote_c03 DESC,contact_support DESC,item_id)::USMALLINT rank_c03 FROM combined"""


def merge_sql(policy, quota):
    """inputs содержит base, ready, c02 и c03, уже допустимые и уникальные."""
    assert policy in ("prefix","share") and 0<=quota<=50
    if not quota:
        return "SELECT request_id,base items FROM inputs"
    if policy=="prefix":
        return f"""WITH chosen AS (SELECT *,list_concat(ready[:10],
            list_filter(c03,lambda i:NOT list_contains(ready[:10],i))[:{quota}]) front FROM inputs)
            SELECT request_id,list_concat(front,list_filter(base,lambda i:NOT list_contains(front,i)))[:100]
            AS items FROM chosen"""
    # Перераспределяем места только внутри графовой добавки. Сохраняем
    # пересечения C01 с исходной сотней и сильнейшие оставшиеся позиции C02.
    return f"""WITH separate AS (SELECT *,
        list_filter(base,lambda i:list_contains(ready,i)) keep01,
        list_filter(c02,lambda i:list_contains(base,i) AND NOT list_contains(ready,i)) pool02,
        list_filter(c03,lambda i:NOT list_contains(base,i))[:{quota}] fresh FROM inputs),
        picked AS (SELECT *,fresh[:len(pool02)] extra FROM separate)
        SELECT request_id,CASE WHEN len(extra)=0 THEN base ELSE list_concat(keep01,extra,
             pool02[:len(pool02)-len(extra)]) END items FROM picked"""
