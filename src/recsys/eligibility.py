"""Общий фильтр для меток, кандидатов и аудита выдачи."""


def eligible_rows(proposals, columns="p.request_id, p.item_id", catalog="snapshot"):
    # p содержит только предложенные пары. В каталог входят объекты среза.
    return f"""
        SELECT {columns}
        FROM {proposals} p
        JOIN requests q ON q.request_id = p.request_id
        JOIN {catalog} s ON s.item_id = p.item_id
            AND s.microcat_id = q.microcat_id AND s.region_id = q.region_id
        ANTI JOIN contacts x ON x.user_id = q.user_id AND x.item_id = p.item_id
        WHERE p.item_id <> q.anchor_item_id
    """


def query_capacity(con):
    """Точное число исключаемых объектов и доступных мест без перебора кандидатов."""
    con.execute("""
        CREATE OR REPLACE TEMP TABLE capacity AS
        WITH sizes AS (
            SELECT microcat_id, region_id, count(*) group_size FROM snapshot GROUP BY ALL
        ), contacted AS (
            SELECT x.user_id, s.microcat_id, s.region_id, count(*) n
            FROM contacts x JOIN snapshot s USING (item_id) GROUP BY ALL
        ), counts AS (
            SELECT q.request_id, q.microcat_id, q.region_id, g.group_size,
                1 + coalesce(c.n, 0) - (a.item_id IS NOT NULL)::INT AS blocked
            FROM requests q JOIN sizes g USING (microcat_id,region_id)
            LEFT JOIN contacted c USING (user_id,microcat_id,region_id)
            LEFT JOIN contacts a ON a.user_id=q.user_id AND a.item_id=q.anchor_item_id
        )
        SELECT *, group_size-blocked AS available FROM counts
    """)


def eligible_pool(pool, anchor="q.anchor_item_id", prior="q.prior"):
    """Для списка из снимка, уже соединённого по microcat_id и region_id запроса."""
    return (f"list_filter({pool}, lambda i: i<>{anchor} "
            f"AND NOT list_contains({prior},i))[:100]")
