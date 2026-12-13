"""Личный источник до границы среза и детерминированное ранжирование B02."""

from dataclasses import dataclass

from .eligibility import eligible_rows
from .storage import export

HALF_LIVES = (6, 24, 72, 168)
WEIGHTS = (1, 3, 5)
QUOTAS = (5, 10, 20, 30, 50, 75, 100)


def build_features(con, destination, cut, hour, day, batches=16):
    # Полная идентичность строки определяется семью исходными полями.
    # user_id однозначно задаётся request_id; метаданные события нужны для дублей.
    con.execute(f"""CREATE OR REPLACE TEMP TABLE observations AS
        SELECT h.user_id,h.item_id,h.event_type,h.event_time_offset_us AS t,
               h.microcat_id AS m,h.region_id AS r,h.location_id AS l
        FROM events h SEMI JOIN requests q USING(user_id)
        WHERE h.event_time_offset_us < {cut} AND h.event_type IN ('view','favorite')""")
    # Сначала связываем с каталогом только наблюдавшиеся (покупатель, объявление).
    # Это исключает дорогой промежуточный join всех объявлений группы со всеми её запросами.
    con.execute("""CREATE OR REPLACE TEMP TABLE located_pairs AS
        SELECT p.user_id,p.item_id,s.microcat_id,s.region_id
        FROM (SELECT DISTINCT user_id,item_id FROM observations) p JOIN snapshot s USING(item_id)""")
    con.execute("""CREATE OR REPLACE TEMP TABLE proposed_pairs AS
        SELECT q.request_id,p.user_id,p.item_id FROM located_pairs p
        JOIN requests q USING(user_id,microcat_id,region_id)""")
    con.execute("DROP TABLE located_pairs")
    allowed = eligible_rows("proposed_pairs", "p.request_id,p.user_id,p.item_id")
    # Сначала присоединяем запрос по request_id, затем объект по item_id.
    # Иной порядок может создать временное произведение запросов и товаров группы.
    previous = con.execute("SELECT current_setting('disabled_optimizers')").fetchone()[0]
    con.execute("SET disabled_optimizers='join_order,build_side_probe_side'")
    try:
        con.execute("CREATE OR REPLACE TEMP TABLE allowed_pairs AS " + allowed)
    finally:
        con.execute("SET disabled_optimizers=?", [previous])
    con.execute("DROP TABLE proposed_pairs")
    con.execute(f"""CREATE OR REPLACE TEMP TABLE ticks AS
        SELECT p.request_id,h.item_id,h.event_type,h.t,count(*)::INTEGER raw_rows,
            count(DISTINCT (h.m,h.r,h.l))::INTEGER events, hash(p.request_id)%{batches} batch
        FROM observations h JOIN allowed_pairs p USING(user_id,item_id)
        GROUP BY p.request_id,h.item_id,h.event_type,h.t""")
    con.execute("DROP TABLE observations")
    con.execute("DROP TABLE allowed_pairs")
    decays = []
    for hours in HALF_LIVES:
        for kind in ("view","favorite"):
            # Одна строка на время и тип. Порядок суммирования внутри типа полный.
            decays.append(f"""coalesce(fsum(events*pow(2.0,-({cut}-t)/{hours*hour})
                ORDER BY t) FILTER (WHERE event_type='{kind}'),0.0) AS {kind}_decay_{hours}""")
    for idx in range(batches):
        query = f"""WITH agg AS (
            SELECT request_id,item_id,
                sum(raw_rows) FILTER(WHERE event_type='view') AS raw_v,
                sum(raw_rows) FILTER(WHERE event_type='favorite') AS raw_f,
                sum(events) FILTER(WHERE event_type='view') AS v,
                sum(events) FILTER(WHERE event_type='favorite') AS f,
                count_if(event_type='view')::INTEGER AS view_timestamps,
                count(DISTINCT (t//1000000-(t%1000000<0)::INT)) FILTER(WHERE event_type='view')::INTEGER AS view_seconds,
                min(t) first_us,max(t) last_us,
                max(t) FILTER(WHERE event_type='view') last_view_us,
                max(t) FILTER(WHERE event_type='favorite') last_favorite_us,
                count(DISTINCT (({cut}-t-1)//{day}))::INTEGER active_days,
                {','.join(decays)}
            FROM ticks WHERE batch={idx} GROUP BY request_id,item_id)
            SELECT * EXCLUDE(raw_v,raw_f,v,f),coalesce(raw_v,0)::INTEGER raw_view_rows,
                coalesce(raw_f,0)::INTEGER raw_favorite_rows,coalesce(v,0)::INTEGER view_rows,
                coalesce(f,0)::INTEGER favorite_rows,f IS NOT NULL has_favorite,
                {cut}-first_us first_age_us,{cut}-last_us last_age_us,
                {cut}-last_view_us view_age_us,{cut}-last_favorite_us favorite_age_us FROM agg"""
        stmt = "CREATE OR REPLACE TEMP TABLE features AS" if idx==0 else "INSERT INTO features"
        con.execute(stmt+" "+query)
    export(con,"FROM features ORDER BY request_id,item_id",destination)


@dataclass(frozen=True)
class Ranking:
    kind: str
    hours: int = 0
    weight: int = 0

    @property
    def name(self):
        if self.kind=="decay":
            return f"decay_h{self.hours}_w{self.weight}"
        return self.kind

    def order(self):
        if self.kind=="recency":
            return "last_view_us DESC,item_id"
        if self.kind=="frequency":
            return "view_seconds DESC,last_view_us DESC,item_id"
        if self.kind=="favorites":
            return "has_favorite DESC,last_us DESC,view_seconds DESC,item_id"
        if self.kind=="decay" and self.hours in HALF_LIVES and self.weight in WEIGHTS:
            return f"(view_decay_{self.hours}+{self.weight}*favorite_decay_{self.hours}) DESC,last_us DESC,item_id"
        raise ValueError(f"Неизвестный вариант {self}")

    def personal_sql(self, source, quota):
        where = "WHERE view_rows>0" if self.kind in ("recency","frequency") else ""
        return f"""SELECT request_id,list(item_id ORDER BY {self.order()})[:{int(quota)}] personal
                   FROM {source} {where} GROUP BY request_id"""


def lists_sql(base, personal, quota, k, *, fill=True):
    """Базовая таблица определяет все запросы. Списки B01 уже проверены и упорядочены."""
    result = (f"list_concat(prefix,list_filter(pop,lambda x: NOT list_contains(prefix,x)))[:{int(k)}]"
              if fill else "prefix")
    return f"""WITH parts AS (
        SELECT b.request_id,b.item_ids pop,coalesce(h.personal[:{int(quota)}],[]::INTEGER[]) prefix
        FROM {base} b LEFT JOIN {personal} h USING(request_id))
        SELECT request_id,{result} item_ids FROM parts"""
