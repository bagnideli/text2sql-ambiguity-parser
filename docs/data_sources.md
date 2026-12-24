# Источники данных и лицензия весов

[Linear Baseline 1.0.0](../README.md#линейный-бейслайн) обучен на русскоязычных запросах к базам данных. В этом разделе описаны происхождение 518 обучающих примеров, изменения исходных материалов и условия распространения файла `model.joblib`.

## Лицензия весов

Веса **Linear Baseline 1.0.0** (`model.joblib`) распространяются по лицензии [Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)](https://creativecommons.org/licenses/by-sa/4.0/). Она охватывает вклад проекта в обученные классификаторы и преобразователи со словарями TF-IDF. В словарях могут встречаться фрагменты исходных текстов.

Для указания авторства используйте название проекта и ссылку на репозиторий. Пример атрибуции для неизменённого файла приведён ниже.

> Linear Baseline 1.0.0 (`model.joblib`), 2026. Проект [text2sql-ambiguity-parser](https://github.com/bagnideli/text2sql-ambiguity-parser). [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

При передаче весов сохраните сведения об авторстве, источниках, лицензиях, предыдущих изменениях и отказе от гарантий. Если вы изменили файл, укажите, что изменилось. При распространении адаптации примените к своему вкладу CC BY-SA 4.0 или другую лицензию, разрешённую [разделом 3(b)](https://creativecommons.org/licenses/by-sa/4.0/legalcode.en#s3b). Дополнительные ограничения на осуществление предоставленных прав запрещены. Модель предоставляется без гарантий в пределах, допускаемых законом. [Полный текст лицензии](https://creativecommons.org/licenses/by-sa/4.0/legalcode.en).

Лицензия весов не распространяется на код проекта, исходные наборы данных и модель E5. Обучающий снимок, исходные бенчмарки, прогнозы по отдельным записям, токенизатор и веса E5 в комплект не входят.

## Происхождение обучающих примеров

Linear Baseline 1.0.0 обучен на 518 записях Development из 86 семейств. Каждая запись учтена один раз по её непосредственному источнику. Несколько вариантов запроса могут происходить от одного задания. Spider учтён через PAUQ.

| Источник | Записей | Использование в проекте |
|---|---:|---|
| PAUQ | 314 | Русские формулировки, схемы и предметные ситуации для адаптации |
| AMBROSIA | 189 | Ситуации с несколькими прочтениями и соответствующие схемы |
| Собственные сценарии | 15 | Два семейства с собственными схемами без внешних заданий |

Для корпуса подготовлены русскоязычные варианты запросов, описания схем в DDL и контексты с уточнениями. Фрагменты запросов размечены заново по семи классам проекта. Эталон определялся по информации, доступной парсеру. Цель обучения — обнаружение неоднозначностей. В этой конфигурации признаки DDL отключены.

### Spider и PAUQ

- [Spider](https://yale-lily.github.io/spider) ([статья, 2018](https://aclanthology.org/D18-1425/)) — Tao Yu, Rui Zhang, Kai Yang, Michihiro Yasunaga, Dongxu Wang, Zifan Li, James Ma, Irene Li, Qingning Yao, Shanelle Roman, Zilin Zhang, Dragomir R. Radev. Исходные задания и схемы распространяются по [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- [PAUQ: Text-to-SQL in Russian](https://aclanthology.org/2022.findings-emnlp.175/) (2022) — Daria Bakshandaeva, Oleg Somov, Ekaterina Dmitrieva, Vera Davydova, Elena Tutubalina. Авторы перевели и адаптировали материалы Spider для русского языка. Использованы [ревизия PAUQ `1c4a286`](https://github.com/ai-spiderweb/pauq/tree/1c4a286e30c883f9b9bd5ca59b27cee76d4544ab) и архив БД `merged_database_2022-06-10.zip`.

В проекте к материалам PAUQ применяются условия Spider **CC BY-SA 4.0**. В [разделе 8 статьи PAUQ](https://aclanthology.org/2022.findings-emnlp.175.pdf#page=10) авторы сообщают о соблюдении условий Spider при сборе данных. Отдельная лицензия на весь набор PAUQ в использованной версии не указана.

### AMBROSIA

[AMBROSIA](https://ambrosia-benchmark.github.io/) ([статья, 2024](https://arxiv.org/abs/2406.19073)) — Irina Saparina и Mirella Lapata. Использована версия данных `1.0.0` по метаданным Croissant. [Авторы указывают](https://github.com/saparina/ambrosia/blob/7de80a41f1ad4f01aed9bb55e734654688b572a8/README.md) лицензию [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). По просьбе авторов сам датасет не размещается на GitHub или Hugging Face. Исходные данные доступны через сайт проекта AMBROSIA.

### Внешняя модель для контекста

[intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) ([технический отчёт, 2024](https://arxiv.org/abs/2402.05672)) — Liang Wang, Nan Yang, Xiaolong Huang, Linjun Yang, Rangan Majumder, Furu Wei. В карточке модели указана лицензия MIT. Энкодер используется без дообучения для ранжирования предложений контекста. Файлы `tokenizer.json` и `onnx/model.onnx` устанавливаются отдельно из [ревизии `614241f`](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3).

## Вспомогательные источники

Эти работы использовались для анализа типов неоднозначностей, сравнения схем и поиска родственных заданий. В обучающем снимке версии 1.0.0 нет записей с этими наборами в качестве непосредственного источника.

- [AmbiQT](https://github.com/testzer0/AmbiQT/tree/2dd908bd4a7173f98fa6637758f4d41852722a5c) — [Adithya Bhaskar, Tushar Tomar, Ashutosh Sathe, Sunita Sarawagi, 2023](https://arxiv.org/abs/2310.13659). Проанализированы преобразования схем и пересечения с PAUQ. В репозитории есть [лицензия MIT](https://github.com/testzer0/AmbiQT/blob/2dd908bd4a7173f98fa6637758f4d41852722a5c/LICENSE.txt). Для материалов из Spider учитываются также условия Spider.
- [CLAMBSQL](https://huggingface.co/datasets/mengxi123/CLAMBSQL/tree/50645679fdb24803583090d4d6c27ec56269f549) и [CLEAR](https://github.com/mengzhang18/CLEAR/tree/d9a45018665ebbfd037c64d3270134caf56f559e) — [Meng Zhang, Kexin Ma, Liyang Xu, Kedi Zhang, Yuanxi Peng, Ruochun Jin, 2025](https://ieeexplore.ieee.org/document/11113237/). Проверены совпадения с AMBROSIA и AmbiQT. В изученных версиях не найдена отдельная лицензия на дополнительную разметку.
- [NoisySP / DTE](https://github.com/wbbeyourself/DTE/tree/60634e5b24a0b3722df1e8c300a46817643b1e6f) — [Bing Wang, Yan Gao, Zhoujun Li, Jian-Guang Lou, 2023](https://aclanthology.org/2023.findings-acl.352/). Изучен метод обнаружения неоднозначных вопросов. Заявленная разметка NoisySP и отдельная лицензия на неё в проверенных материалах не найдены.
