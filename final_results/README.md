# Итоговые результаты (по ним написан отчёт)

- `summary.csv` — mean / std по 3 сидам для каждого (dataset, split, config); `runs.csv` — по одной строке
  на прогон (210 нейросетевых + 64 бейзлайна). Собраны `recsys aggregate` из W&B 8 Dec 2026.
- `ablation_c/` — выход `scripts/ablation_c.py` (512 случайных пользователей vs все, ML-1M LOO).
- `tables/` — выход `scripts/report_tables.py`: все таблицы отчёта (`tables.md` и по `.tex` на таблицу).
