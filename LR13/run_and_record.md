# ЛР 13 · Запуск и запись демонстрации

Нужен Python 3.12. Запуск проверен на Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0 и scikit-learn 1.8.0. Из папки, в которую распакован архив:

```bash
cd LR13
python -m pip install -r requirements.txt
python -m unittest -v
python record_demo.py
```

Рекордер создаёт временную копию учебного каталога и новую рабочую папку без журнала. Он отправляет запросы и действия реальными вызовами `alpha.py`, проверяет ответы и удаляет временную копию по завершении. В архиве сохранены:

- [walkthrough.cast](results/walkthrough.cast) — запись терминала в asciicast v2. При наличии asciinema её можно открыть командой `asciinema play results/walkthrough.cast`.
- [walkthrough.txt](results/walkthrough.txt) — текст команд, полный вывод процессов и коды выхода.
- [walkthrough.json](results/walkthrough.json) — запросы, полные ответы, выходные коды, длительность и SHA-256 учебных данных.

Текущая запись длится около 11 секунд. В JSON указано точное время этого прогона. При новом запуске длительность и временные метки журнала могут измениться.

## Ручное прохождение

```bash
printf '%s\n' '{"query":"защитить сварочный участок занавесом"}' | python alpha.py search
python alpha.py source D03
python alpha.py select D03
python alpha.py selection 1
printf '%s\n' '{"query":"   "}' | python alpha.py search
printf '%s\n' '{"query":"minimalist abstract poster"}' | python alpha.py search
printf '%s\n' '{"query":"недостаточное освещение"}' | python alpha.py search --simulate-failure
```

Если журнал уже использовался, подставьте ID из ответа `select` в команду `selection`. Ручной режим использует `runtime/search.jsonl` для событий поиска и `runtime/feedback.sqlite3` для решений автора. В режиме `--simulate-failure` подменяется только путь к словарю во временном конфигурационном файле. Поисковый модуль самостоятельно переходит на baseline с исходной политикой допуска.

После установки библиотек демонстрация работает локально. Для неё достаточно файлов из архива. [Сценарий](walkthrough.md) · [Ограничения](limitations.md)
