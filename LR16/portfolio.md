# Портфолио А. О. Сметанина · ЛР1–15

[Личный репозиторий](https://github.com/Jabovich/Applications-of-Machine-Learning-in-the-Creative-Industries) · [Карты вклада](contributions.md) · [Материалы защиты](README.md)

## ЛР1–4 · ДО.СКИФ

В [таблице статусов проекта](https://github.com/Jabovich/Applications-of-Machine-Learning-in-the-Creative-Industries/blob/main/README.md) первые четыре работы отмечены как загруженные в [ДО.СКИФ](https://do.skif.donstu.ru/). Для просмотра ответов требуется вход на платформу и доступ к курсу. Личные ответы с другой учётной записи не проверялись.

| ЛР | Материал | Роль в проекте |
|---|---|---|
| 1 | План работы | Цели проекта, ответственность аналитика и этапы работы. |
| 2 | Команда и метрики | Распределение ролей. Первоначальные ROC-AUC и MAE относятся к плану. В итоговом пилоте использованы Brier и AP. |
| 3 | [Задание в ДО.СКИФ](https://do.skif.donstu.ru/mod/assign/view.php?id=107173) | Отдельный практикум CRISP-DM. Результаты по КП получены в других работах. |
| 4 | Паспорт данных 1.0 | Первичный реестр из 12 632 строк, схема и ограничения доступа. |

## ЛР5–15 · GitHub

Номер открывает папку лабораторной работы, название — основной материал.

| ЛР | Материал | Результат |
|---|---|---|
| [5](https://github.com/Jabovich/Applications-of-Machine-Learning-in-the-Creative-Industries/tree/main/LR5) | [Исторический анализ](https://github.com/Jabovich/Applications-of-Machine-Learning-in-the-Creative-Industries/blob/main/LR5/lr5_results/quality_review.md) | В ранней очистке оставляли первое вхождение номера, получали 13 525 КП. |
| [6](https://github.com/Jabovich/Applications-of-Machine-Learning-in-the-Creative-Industries/tree/main/LR6) | [Подготовка и разметка](https://github.com/Jabovich/Applications-of-Machine-Learning-in-the-Creative-Industries/blob/main/LR6/README.md) | Корпус для поиска версии 1.2 содержит 12 803 описания. В пилоте 20 пар, из них 19 с числовыми оценками. |
| [7](https://github.com/Jabovich/Applications-of-Machine-Learning-in-the-Creative-Industries/tree/main/LR7) | [Базовый поиск](https://github.com/Jabovich/Applications-of-Machine-Learning-in-the-Creative-Industries/blob/main/LR7/validation_baseline.csv) | TF-IDF и косинусное сходство. Веса рассчитаны на обучающей части. |
| [8](https://github.com/Jabovich/Applications-of-Machine-Learning-in-the-Creative-Industries/tree/main/LR8) | [Метрики и ошибки](https://github.com/Jabovich/Applications-of-Machine-Learning-in-the-Creative-Industries/blob/main/LR8/error_taxonomy.md) | На переформулировках поиск терял релевантные примеры из-за несовпадения слов. |
| [9](https://github.com/Jabovich/Applications-of-Machine-Learning-in-the-Creative-Industries/tree/main/LR9) | [Сравнение вариантов](https://github.com/Jabovich/Applications-of-Machine-Learning-in-the-Creative-Industries/blob/main/LR9/comparison.md) | На четырёх переформулировках NDCG@3 выросла с 0,0122 до 0,4667. Независимый тест поиска не размечен. |
| [10](https://github.com/Jabovich/Applications-of-Machine-Learning-in-the-Creative-Industries/tree/main/LR10) | [Архитектура](https://github.com/Jabovich/Applications-of-Machine-Learning-in-the-Creative-Industries/blob/main/LR10/architecture.md) | Словарь перед TF-IDF и резервный режим с теми же правами доступа. |
| [11](https://github.com/Jabovich/Applications-of-Machine-Learning-in-the-Creative-Industries/tree/main/LR11) | [Контракт модуля](https://github.com/Jabovich/Applications-of-Machine-Learning-in-the-Creative-Industries/blob/main/LR11/contract.md) | Проверка запроса, источника и разрешений. |
| [12](https://github.com/Jabovich/Applications-of-Machine-Learning-in-the-Creative-Industries/tree/main/LR12) | [Протокол обратной связи](https://github.com/Jabovich/Applications-of-Machine-Learning-in-the-Creative-Industries/blob/main/LR12/feedback_protocol.md) | Сохранение выбора и рассмотрение исправлений отдельно от модели. |
| [13](https://github.com/Jabovich/Applications-of-Machine-Learning-in-the-Creative-Industries/tree/main/LR13) | [Поисковая альфа](https://github.com/Jabovich/Applications-of-Machine-Learning-in-the-Creative-Industries/blob/main/LR13/README.md) | Учебный поиск, выбор примера и повторное чтение из журнала. [Запись терминала](https://github.com/Jabovich/Applications-of-Machine-Learning-in-the-Creative-Industries/blob/main/LR13/results/walkthrough.cast). |
| [14](https://github.com/Jabovich/Applications-of-Machine-Learning-in-the-Creative-Industries/tree/main/LR14) | [Ограничения и отказы](https://github.com/Jabovich/Applications-of-Machine-Learning-in-the-Creative-Industries/blob/main/LR14/failure_examples.md) | Проверки контроля доступа и риска ошибочной интерпретации сходства. |
| [15](https://github.com/Jabovich/Applications-of-Machine-Learning-in-the-Creative-Industries/tree/main/LR15) | [Проверка сценария](https://github.com/Jabovich/Applications-of-Machine-Learning-in-the-Creative-Industries/blob/main/LR15/research_findings.md) | Три ИИ-симуляции и 20 реальных команд. Интервью с сотрудниками не проводились. |

## Актуальные версии и связь с защитой

В [финальном анализе](16.ipynb) из 13 535 строк исторического реестра исключены 9 точных копий и обе разные версии одного номера. Осталось 13 524 строки. Отдельный источник для моделирования — 430 черновиков из БД. Общего подтверждённого ключа у двух источников нет.

Для поисковой альфы действуют [Model Card 1.1](https://github.com/Jabovich/Applications-of-Machine-Learning-in-the-Creative-Industries/blob/main/LR15/model_card_v1.1.md) и [реестр рисков 1.1](https://github.com/Jabovich/Applications-of-Machine-Learning-in-the-Creative-Industries/blob/main/LR15/risk_register_v1.1.md) из ЛР15. Версии 1.0 из ЛР14 сохранены для истории.

[Командный эксперимент](https://github.com/MysticalHeat/ml-creative-industries/blob/e10ab04977e5f927d58b5f084d4b5193f97e2b80/lab16/kaizen-defense/pilot/%D0%92%D1%8B%D0%B2%D0%BE%D0%B4%D1%8B_%D0%B4%D0%BB%D1%8F_%D0%B7%D0%B0%D1%89%D0%B8%D1%82%D1%8B.md) оценивает прогноз отказа. [Демонстратор со слайда 7](https://github.com/MysticalHeat/ml-creative-industries/tree/e10ab04977e5f927d58b5f084d4b5193f97e2b80/lab13) показывает работу эксперта с прежней базовой моделью. Метрики поискового модуля из ЛР7–9 к этому прогнозу не относятся.
