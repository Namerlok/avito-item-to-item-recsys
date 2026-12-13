"""Компактные временные таблицы и рисунки из результатов DuckDB."""

import json

import matplotlib
import polars as pl

from common import OUT, save

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def result(name):
    return json.loads((OUT / (name + ".json")).read_text())


hours = pl.read_json(OUT / "hours.json").with_columns(
    (pl.col("hour") // 24).alias("day"), (pl.col("hour") % 24).alias("phase"))
hours.select("hour","event_type","n").write_csv(OUT / "time_hour.tsv", separator="\t")
for key in ("day", "phase"):
    grouped = (hours.group_by(key, "event_type").agg(pl.col("n").sum())
               .pivot(on="event_type", index=key, values="n").sort(key)
               .with_columns(pl.sum_horizontal("view","favorite","first_text_message").alias("total")))
    grouped.write_csv(OUT / f"time_{key}.tsv", separator="\t")
daily = pl.read_csv(OUT / "time_day.tsv", separator="\t")
phase = pl.read_csv(OUT / "time_phase.tsv", separator="\t")
totals = hours.group_by("hour").agg(pl.col("n").sum()).sort("hour")
save("time_summary",dict(days=daily.height,hours=totals.height,
                         min_hour=totals.sort("n").row(0,named=True),
                         max_hour=totals.sort("n",descending=True).row(0,named=True),
                         min_day=daily.sort("total").row(0,named=True),
                         max_day=daily.sort("total",descending=True).row(0,named=True)))

plt.rcParams.update({"figure.dpi":125,"axes.spines.top":False,"axes.spines.right":False})
fig, axes = plt.subplots(2, 1, figsize=(9,6.6), layout="constrained")
axes[0].plot(totals["hour"]/24,totals["n"]/1000,color="#246579",lw=.9)
axes[0].set(xlabel="Сутки относительно нуля",ylabel="Тыс. событий за час",
            title="История по часовым интервалам")
for col,label in [("view","Просмотр"),("favorite","Избранное"),("first_text_message","Сообщение")]:
    axes[1].plot(phase["phase"],phase[col]/phase[col].sum()*100,label=label)
axes[1].set(xlabel="Час внутри относительных суток",ylabel="Доля событий типа, %")
axes[1].legend()
fig.savefig(OUT/"time.png")
plt.close(fig)

fig,ax=plt.subplots(figsize=(8,4.2),layout="constrained")
for col,label in (("from_first","Первый просмотр"),("from_last","Последний просмотр"),
                  ("from_fav","Последнее избранное")):
    dist=result("message_intervals")[col]
    keys=("s60","s300","s1800","s3600","s21600","s86400")
    ax.plot(range(6),[100*dist["bins"][k]/dist["n"] for k in keys],marker="o",label=label)
ax.set_xticks(range(6),["1 мин","5 мин","30 мин","1 ч","6 ч","24 ч"])
ax.set(xlabel="Прошло до первого сообщения",ylabel="Накопленная доля, %",
       title="Только пары с соответствующим строго предшествующим событием")
ax.legend()
fig.savefig(OUT/"messages.png")
plt.close(fig)

fig,ax=plt.subplots(figsize=(8,4.2),layout="constrained")
for s in result("slices"):
    cols=("h1","h6","h24","h72","viewed")
    ax.plot(range(5),[100*s[k]/s["positives"] for k in cols],marker="o",
            label=f"Срез {s['cut_seconds']//86400} сут.")
ax.set_xticks(range(5),["1 ч","6 ч","24 ч","72 ч","Всё прошлое"])
ax.set(xlabel="Глубина поиска просмотра в личной истории",ylabel="Доля меток, %",
       title="Покрытие будущих допустимых контактов прошлыми просмотрами")
ax.legend()
fig.savefig(OUT/"revisits.png")
plt.close(fig)
