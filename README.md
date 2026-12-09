# gSASRec: воспроизведение и сравнение с sampled softmax / logQ / Correcting the LogQ

Курсовой проект. Воспроизводим gSASRec (Petrov & Macdonald, RecSys'23) и сравниваем его с
sampled softmax (uniform, in-batch, popularity, MNS) с поправками logQ (Yi et al. 2019) и improved
logQ (Khrylchenko et al., RecSys'25). Плюс сильные бейзлайны, LOO и глобальный temporal split,
калибровка, разрезы и абляции. Сетка экспериментов задана в `src/recsys/experiments.py`.
Итоговые таблицы, по которым написан отчёт, лежат в `final_results/`.

## Установка

```bash
uv sync                 # Python 3.11, зависимости из uv.lock
uv run pytest -q        # 36 тестов на маленьком синтетическом датасете, CPU, ~0.5–1.5 мин
```

Логирование в Weights & Biases (по желанию): `export WANDB_API_KEY=<ключ>` и, если нужно,
`export WANDB_ENTITY=<entity>`; проект по умолчанию `RecSys` (`--log.project`). Без W&B:
`--wandb-mode disabled` (или `offline`), все результаты всё равно пишутся в `outputs/`.

## 1. Данные

```bash
uv run recsys data-download            # сырьё в ./data/raw, с докачкой и sha256
uv run recsys data-prepare             # ./data/processed/<dataset>/*.parquet + stats.json
```

Датасеты: `ml1m` (GroupLens), `beauty` (Amazon 2014, 5-core + meta), `ml1m_bert4rec` (точный файл
BERT4Rec/gSASRec для sanity-check). Препроцессинг:
- фильтр как в скрипте SASRec: один проход, пользователь ≥ 5 и айтем ≥ 5 взаимодействий;
- стабильная сортировка по (user, timestamp), при равных timestamp сохраняется порядок строк файла;
- explicit → implicit, рейтинг хранится только для разрезов.

`stats.json` показывает расхождение с опубликованной статистикой (ML-1M и Beauty совпадают точно)
и долю пользователей, у которых LOO-таргет делит timestamp с предыдущим событием.
Если какой-то URL недоступен, скачайте файл вручную в `data/raw/<dataset>/` (имена файлов в
`src/recsys/data/download.py`) и повторите `data-prepare`.

Перенести готовые данные на другую машину: `recsys data-pack` → `data/recsys-data-v1.tar.zst`
(+ sha256), там `recsys data-fetch --url <ссылка или путь> --sha256 <sha256>`.

## 2. Обучение

Каждый прогон сетки задаётся своим run id `<dataset>-<split>-<config>-s<seed>`:

```bash
uv run recsys grid                                      # все 210 прогонов по группам
uv run recsys grid --group main --pattern 'ml1m-loo-*'  # фильтр
uv run recsys train --run-id ml1m-loo-gsasrec-s0        # один прогон: обучение + тест
uv run recsys train-grid --group main                   # подряд всю группу (готовые пропускаются)
uv run recsys train-grid                                # всю сетку
```

Группы сетки (210 прогонов, 3 сида):

| группа | что | прогонов |
|---|---|---|
| `main` | ML-1M и Beauty × {LOO, temporal}: 13–14 конфигов | 159 |
| `ablation` | ML-1M LOO: абляции A, B, C и проверка Correcting the LogQ (batch 32/512) | 42 |
| `sanity` | SASRec и gSASRec на файле BERT4Rec ML-1M | 6 |
| `tune` | $t$ для gSASRec на Beauty, $t\in\lbrace0.5, 0.75, 0.9\rbrace$, 1 сид | 3 |

Время: одна GPU уровня L4 (bf16), прогон ML-1M ≈ 16 мин, Beauty ≈ 4 мин; вся сетка ≈ 40 GPU-ч
обучения. Прогоны независимы, их можно раздать по нескольким GPU (`--pattern`). Прерванный прогон
при повторном запуске продолжается с `last.ckpt`.

Результаты прогона: `outputs/runs/<run_id>/` — `results.json` (все метрики, кривые, время, эпохи),
`test_ranks.npz` (тройки $(u, i^{\ast}, r)$), `ckpt/best.ckpt`, а для ML-1M LOO ещё
`val_per_user.npz` (для абляции C). Корни переопределяются через `$RECSYS_DATA` и `$RECSYS_OUT`.

Произвольный конфиг и бейзлайны:

```bash
uv run recsys train-custom --data.dataset beauty --loss.objective ssm \
    --loss.sampler inbatch --loss.correction improved --log.mode disabled
uv run recsys baseline --model ials --dataset ml1m --split loo --n-trials 30   # CPU, Optuna по val
```

Все бейзлайны (pop, decaypop-exp/pow/win, markov, itemknn, ease, ials-default, ials, bpr), ≈ 1–2 ч CPU:

```bash
for d in ml1m beauty; do for s in loo temporal; do
  for m in pop decaypop-exp decaypop-pow decaypop-win markov itemknn ease ials-default ials bpr; do
    uv run recsys baseline --model $m --dataset $d --split $s
  done; done; done
```

## 3. Сводные таблицы, абляция C и таблицы отчёта

```bash
uv run recsys aggregate --local-dir outputs   # из ./outputs → results/{runs,summary}.csv, results/tables_*.md
uv run recsys aggregate                       # то же из W&B-проекта ($WANDB_ENTITY/RecSys)
uv run python scripts/ablation_c.py           # 512 случайных пользователей vs все → ./ablation_c/
uv run python scripts/report_tables.py --res results --abl-c ablation_c   # таблицы отчёта → results/tables/
```

Все числа отчёта берутся из `scripts/report_tables.py`. Его выход на итоговых данных лежит в
`final_results/tables/` (`uv run python scripts/report_tables.py` без аргументов пересобирает его).
Таблица данных строится, если есть `data/processed/*/stats.json` (их пишет `recsys data-prepare`).

По каждому конфигу считается mean ± std по 3 сидам. В таблицах `≈` означает, что разница средних
(с gSASRec в основных таблицах, внутри пары в таблицах разностей) не превышает сумму стандартных
отклонений («в пределах шума»). Прогон сетки
попадает в таблицы, только если обучен ровно с конфигом, который сетка задаёт сейчас (хэш конфига);
если такой прогон есть несколько раз, берётся последний.

`scripts/ablation_c.py` для каждого из 12 прогонов ML-1M LOO (SASRec, gSASRec, Softmax, SSM)
берёт 2000 случайных подмножеств по 512 пользователей и заново проигрывает на них раннюю остановку
по сохранённым per-user кривым валидации.

## Структура

```
src/recsys/
  data/download.py   URL и зеркала, докачка, sha256
  data/prepare.py    парсинг, фильтр, стабильная сортировка, stats.json
  data/pack.py       архив zstd + manifest для переноса данных
  data/splits.py     LOO и глобальный temporal, примеры (u, H, i*)
  data/datamodule.py Lightning DataModule (shifted sequence, последние 200 событий)
  models.py          SASRec, структурно как gSASRec-pytorch
  losses.py          BCE/gBCE/wBCE/focal, softmax, SSM + сэмплеры (uniform/in-batch/popularity/MNS),
                     logQ, improved logQ, gBCE с поправкой (iw/shift), маскирование accidental hits
  metrics.py         ранги с ничьими, HR/NDCG/MRR/Prec, coverage/ARP/novelty/entropy/Gini/ILD,
                     калибровка (S(e), reliability, ECE, бакеты), разрезы
  module.py          Lightning-модуль: шаг обучения, валидация на всех пользователях, тест
  train.py           прогон: прогрев + ранняя остановка, чекпойнты, W&B, сохранение результатов
  baselines/         Pop, DecayPop (exp/pow/window), Markov, ItemKNN, EASE, iALS (implicit, BM25/TF-IDF), BPR + Optuna
  experiments.py     сетка экспериментов (единственный источник правды о прогонах)
  aggregate.py       таблицы mean ± std
  cli.py             команды `recsys ...`
scripts/ablation_c.py  абляция C (512 vs все пользователи) и её графики
scripts/report_tables.py  все таблицы и числа отчёта
final_results/       итоговые csv, абляция C и таблицы отчёта (tables/)
tests/               тесты лоссов (сверка gBCE с gSASRec-pytorch, точность Q, improved logQ),
                     метрик, сплитов (без утечек) и end-to-end smoke
```

## Отличия от оригинального кода (сознательные)

- Валидация на всех пользователях. Ранняя остановка по полным эпохам (patience 20, min_delta
  $10^{-4}$), но не раньше 10k шагов при батче 128 (`optim.min_sequences`): у gBCE долгое
  начальное плато на уровне популярности. У gBCE с in-batch негативами на ML-1M (15 прогонов)
  patience 100 эпох и max_epochs 1000: после плато они растут лесенкой со ступенями длиннее
  20 эпох.
- Негативы, совпадающие с позитивом, маскируются везде, кроме прогона `abl-c-nomask`.
- In-batch негативы сэмплируются с возвращением из позитивов батча, поэтому
  $Q_ {B}(d) = c_ {B}(d) / M$ точно. У MNS используется точная смесь $Q$.
- Эмбеддинги инициализируются truncated normal со std 0.02. При torch-дефолте $N(0,1)$, как в
  gSASRec-pytorch, стартовые логиты огромные (начальный softmax-лосс ≈ 29 вместо $\log N$ ≈ 8),
  и на ML-1M модель за несколько эпох почти не сдвигается с места. Вернуть дефолт:
  `--model.init-std 0`.
- Фиксированные сиды {0, 1, 2}, bf16-mixed на GPU, скоры для оценки считаются в fp32
  (чтобы bf16 не создавал искусственных ничьих).
- В temporal холодные айтемы (которых нет в train) исключаются и из таргетов, и из кандидатов.
- iALS использует конвенцию `implicit`: confidence $= \alpha\cdot\tilde x$.
