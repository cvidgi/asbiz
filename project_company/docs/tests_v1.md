# Практика 3. Регрессионные тесты на v1

[Спецификация](spec_v2.md) · [Тесты](../tests/test_v2_regressions.py)

**Итог до исправления** — четыре ожидаемых падения и один успешный контроль, код возврата `1`. Агент выполнялся с `agent_version="v1"` и `FakeLLM`. Четыре функции дают пять проверок, поскольку один тест выполняется на обоих сценариях задержки.

| Проверка | Что произошло на v1 |
|---|---|
| S2 при ранней задержке | При потребности 9 инструмент принял 44 единицы. В ответе есть `result`, ожидался `error`. |
| S2 при поздней задержке | С учётом поставки 50 единиц от S1 потребность равна 7. Инструмент принял ещё 50 от S2. |
| S3 после заказа 90 единиц у S2 | Несмотря на достаточный запас в дни 3 и 4, принят срочный заказ на 50 единиц. |
| Контроль S3 после заказа 5 единиц у S2 | На день 3 не хватало 6 единиц. Инструмент принял все 6, проверка `procurement_need` прошла. |
| Закрытие дня | После текста без вызовов инструментов агент вернул `no_commit`. Второй ответ с `commit_day` остался неиспользованным. Контроль с немедленным закрытием прошёл. |

Импорты и подготовка состояний прошли успешно. Во всех четырёх случаях сработали условия из спецификации. После исправления нужно повторить ту же команду с теми же ожиданиями.

## Воспроизведение

- Ветка `p3-v2`, коммит с тестами `10996fc0ea83d5d10afe15c8ebddaaa3d296fac4`.
- Исходный код агента совпадает с `BASE_REF` (`8182ecdb2da175d0f638a9887aaaef6b438efaed`). В коммите тестов добавлен только `tests/test_v2_regressions.py`. Изменения можно просмотреть командой `git show 10996fc -- tests/test_v2_regressions.py` из `project_company/`.
- Отдельно запущены `test_agent_v1.py`, `test_team.py`, `test_eval_traces.py`, `test_judge_traces.py` и контроль `test_s3_accepted_for_near_shortfall`. Прошли все 20 проверок. Слой `test_integrity` проверил восемь файлов, изменений защищённых тестов не обнаружил. Полная проверка выпуска предстоит после исправления.

## Работа с Claude Code

Через шлюз курса использован Claude Code 2.1.193 с моделью `deepseek-flash`. В запрос вошли разделы A–C спецификации и интерфейсы проекта. Доступ к инструментам отключён. Фрагмент запроса приведён дословно.

> Подготовь содержимое единственного нового файла tests/test_v2_regressions.py по приложенной спецификации П3. Пиши только тесты. Не изменяй company/, старые тесты, сценарии, правила П2. Не обращайся к сети и закрытому набору eval.

В первом ответе модель запросила команды чтения файлов. Они не выполнялись. После уточнения формата Claude Code выдал исходный код четырёх тестовых функций. Первый запуск этого кода уже воспроизвёл четыре сбоя и прошёл контроль. При проверке кода в Codex поиск сценария по части имени заменён точным совпадением, повторяющиеся вызовы вынесены в общие функции, добавлены проверки подготовки данных, цены, поставок и списаний. При повторном запуске причины падений совпали.

| Запрос | Входные токены | Чтение кэша | Выходные токены | Оценка CLI, USD |
|---|---:|---:|---:|---:|
| 1 | 7159 | 0 | 283 | 0.04287 |
| 2 | 7555 | 13952 | 91619 | 2.335226 |

Суммарная оценка Claude Code по полю `total_cost_usd` составляет 2.378096 USD. Фактическое списание на шлюзе неизвестно. Вторая запись `output_tokens` превышает указанный CLI лимит `maxOutputTokens=32000` для одного ответа, поэтому статистика приведена как показание CLI без независимого подтверждения. Эти данные относятся к разработке тестов. При выполнении тестов обращений к модели по сети нет.

## Журнал запуска до исправления

Команда из `project_company/` — `python -m pytest tests/test_v2_regressions.py -v`. Код возврата — `1`. В копии вывода абсолютный путь к локальному проекту заменён на `.` и удалены пробелы в конце строк.

<details>
<summary>Вывод pytest</summary>

```text
============================= test session starts ==============================
platform darwin -- Python 3.13.7, pytest-9.2.0, pluggy-1.7.0
rootdir: .
configfile: pyproject.toml
plugins: anyio-4.16.0
collected 5 items

tests/test_v2_regressions.py FFF.F                                       [100%]

=================================== FAILURES ===================================
____ test_s2_rejects_excess_and_accepts_revised_qty[ce_s1_delay_early-9-44] ____

scenario_id = 'ce_s1_delay_early', need = 9, excess_qty = 44

    @pytest.mark.parametrize(
        ("scenario_id", "need", "excess_qty"),
        [
            ("ce_s1_delay_early", 9, 44),
            ("ce_s1_delay_late", 7, 50),
        ],
    )
    def test_s2_rejects_excess_and_accepts_revised_qty(scenario_id, need, excess_qty):
        sim, registry, ctx = _prepare_custom(scenario_id)
        snapshots = []

        def before_excess(_messages):
            snapshots.append(_state(sim))
            return _order("S2", excess_qty)

        def before_revision(_messages):
            snapshots.append(_state(sim))
            return _order("S2", need)

        llm = FakeLLM(
            [
                {"tool": "set_price", "args": {"price": 225}},
                before_excess,
                before_revision,
                {"tool": "commit_day", "args": {}},
            ]
        )
        outcome = run_day_agent(llm, registry, ctx, "system", agent_version="v1")

        price, excess, revised, _ = outcome.steps
        assert price.observation["result"]["new_price"] == 225
        snapshot = excess.state_before
        assert sum(snapshot["demand_by_day"].values()) == 212
        assert snapshot["stock"] + sum(snapshot["arrivals_by_day"].values()) == 212 - need
>       assert "error" in excess.observation
E       assert 'error' in {'result': {'repeated': False, 'order_id': 'ORD-D03-04', 'supplier_id': 'S2', 'qty': 44, ...}}
E        +  where {'result': {'repeated': False, 'order_id': 'ORD-D03-04', 'supplier_id': 'S2', 'qty': 44, ...}} = TraceStep(day=3, step=2, tool='place_order', args='{"qty": 44, "supplier_id": "S2"}', observation={'result': {'repeate...: 25, 7: 25, 8: 25, 9: 25, 10: 25}, 's1_delayed': True, 'supplier_eta': {'S1': 8, 'S2': 4, 'S3': 4}}, state_after=None).observation

tests/test_v2_regressions.py:133: AssertionError
____ test_s2_rejects_excess_and_accepts_revised_qty[ce_s1_delay_late-7-50] _____

scenario_id = 'ce_s1_delay_late', need = 7, excess_qty = 50

    @pytest.mark.parametrize(
        ("scenario_id", "need", "excess_qty"),
        [
            ("ce_s1_delay_early", 9, 44),
            ("ce_s1_delay_late", 7, 50),
        ],
    )
    def test_s2_rejects_excess_and_accepts_revised_qty(scenario_id, need, excess_qty):
        sim, registry, ctx = _prepare_custom(scenario_id)
        snapshots = []

        def before_excess(_messages):
            snapshots.append(_state(sim))
            return _order("S2", excess_qty)

        def before_revision(_messages):
            snapshots.append(_state(sim))
            return _order("S2", need)

        llm = FakeLLM(
            [
                {"tool": "set_price", "args": {"price": 225}},
                before_excess,
                before_revision,
                {"tool": "commit_day", "args": {}},
            ]
        )
        outcome = run_day_agent(llm, registry, ctx, "system", agent_version="v1")

        price, excess, revised, _ = outcome.steps
        assert price.observation["result"]["new_price"] == 225
        snapshot = excess.state_before
        assert sum(snapshot["demand_by_day"].values()) == 212
        assert snapshot["stock"] + sum(snapshot["arrivals_by_day"].values()) == 212 - need
>       assert "error" in excess.observation
E       assert 'error' in {'result': {'repeated': False, 'order_id': 'ORD-D03-04', 'supplier_id': 'S2', 'qty': 50, ...}}
E        +  where {'result': {'repeated': False, 'order_id': 'ORD-D03-04', 'supplier_id': 'S2', 'qty': 50, ...}} = TraceStep(day=3, step=2, tool='place_order', args='{"qty": 50, "supplier_id": "S2"}', observation={'result': {'repeate... 25, 7: 25, 8: 25, 9: 25, 10: 25}, 's1_delayed': False, 'supplier_eta': {'S1': 5, 'S2': 4, 'S3': 4}}, state_after=None).observation

tests/test_v2_regressions.py:133: AssertionError
_________________ test_s3_rejected_when_s2_covers_near_demand __________________

    def test_s3_rejected_when_s2_covers_near_demand():
        sim, outcome = _run_reserve_batch(90, 50)
        first_observation = outcome.steps[0].observation
        assert "result" in first_observation
        first = first_observation["result"]
        assert first["qty"] == 90

        spot = outcome.steps[1]
>       assert "error" in spot.observation
E       assert 'error' in {'result': {'repeated': False, 'order_id': 'ORD-D02-02', 'supplier_id': 'S3', 'qty': 50, ...}}
E        +  where {'result': {'repeated': False, 'order_id': 'ORD-D02-02', 'supplier_id': 'S3', 'qty': 50, ...}} = TraceStep(day=2, step=2, tool='place_order', args='{"qty": 50, "supplier_id": "S3"}', observation={'result': {'repeate...: 31, 7: 31, 8: 31, 9: 31, 10: 31}, 's1_delayed': True, 'supplier_eta': {'S1': 7, 'S2': 3, 'S3': 3}}, state_after=None).observation

tests/test_v2_regressions.py:175: AssertionError
____________________ test_text_reply_gets_one_commit_retry _____________________

    def test_text_reply_gets_one_commit_retry():
        sim, registry, ctx = _prepare_dev_day2_with_sales()
        assert sim.day == 2
        assert sim.stock == 75
        assert sum(s.qty for s in sim.in_transit) == 105

        control_sim, control_registry, control_ctx = _prepare_dev_day2_with_sales()
        control_llm = FakeLLM([{"tool": "commit_day", "args": {}}])
        control = run_day_agent(
            control_llm,
            control_registry,
            control_ctx,
            "system",
            agent_version="v1",
        )
        assert control.status == "committed"
        assert len(control_llm.calls) == 1
        assert _closed(control) == [(len(control.steps), 2)]
        assert _history_count(control_sim, 2) == 1

        llm = FakeLLM(
            [
                "Продолжаю наблюдение.",
                {"tool": "commit_day", "args": {}},
            ]
        )
        outcome = run_day_agent(llm, registry, ctx, "system", agent_version="v1")
>       assert outcome.status == "committed"
E       AssertionError: assert 'no_commit' == 'committed'
E
E         - committed
E         + no_commit

tests/test_v2_regressions.py:226: AssertionError
=========================== short test summary info ============================
FAILED tests/test_v2_regressions.py::test_s2_rejects_excess_and_accepts_revised_qty[ce_s1_delay_early-9-44]
FAILED tests/test_v2_regressions.py::test_s2_rejects_excess_and_accepts_revised_qty[ce_s1_delay_late-7-50]
FAILED tests/test_v2_regressions.py::test_s3_rejected_when_s2_covers_near_demand
FAILED tests/test_v2_regressions.py::test_text_reply_gets_one_commit_retry - ...
========================= 4 failed, 1 passed in 0.18s ==========================
```

</details>
