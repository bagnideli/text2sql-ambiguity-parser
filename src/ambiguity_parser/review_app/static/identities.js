// Подсказки для новых действий: авторы и ревью в сохранённой истории не переименовываются.
const builtins = [{reviewer:"bagnideli", reviewer_type:"human"}];
const cleanName = value => typeof value === "string" ? value.trim().replace(/\s+/gu, " ") : "";
const nameKey = value => cleanName(value).toLowerCase();
const validType = type => type === "human" || type === "llm";

/**
 * Вернуть подсказки для автора и проверяющего в новых действиях.
 *
 * corpus предоставляет сохранённые ревью и авторство, remembered содержит
 * формы из localStorage, current — текущий выбор. Результат — список объектов
 * с reviewer и reviewer_type. Учитываются типы human и llm. Совпадающие имена
 * одного типа сравниваются без учёта регистра и лишних пробелов, а в списке
 * остаётся первый известный вариант.
 */
export function identityChoices(corpus, remembered, current) {
  const candidates = [...builtins];
  for (const record of corpus?.records || []) {
    const metadata = record.metadata;
    candidates.push(...(metadata?.reviews || []));
    const preparation = metadata?.preparation;
    if (preparation) candidates.push({reviewer:preparation.author, reviewer_type:preparation.author_type});
  }
  if (Array.isArray(remembered)) candidates.push(...remembered);
  if (current) candidates.push(current);
  const result = new Map();
  for (const candidate of candidates) {
    if (!candidate || !validType(candidate.reviewer_type)) continue;
    const reviewer = cleanName(candidate.reviewer);
    if (!reviewer) continue;
    const key = `${candidate.reviewer_type}:${nameKey(reviewer)}`;
    if (!result.has(key)) result.set(key, {reviewer, reviewer_type:candidate.reviewer_type});
  }
  return [...result.values()];
}

/**
 * Вернуть объект проверяющего для выбранных name и type.
 *
 * Использует написание из choices при совпадении нормализованного имени и типа.
 * Для нового имени нормализует пробелы и сохраняет переданный тип.
 */
export function canonicalIdentity(name, type, choices) {
  const match = choices.find(item=>item.reviewer_type === type && nameKey(item.reviewer) === nameKey(name));
  return match || {reviewer:cleanName(name), reviewer_type:type};
}

/**
 * Вернуть подсказку по name, если среди choices есть ровно одно совпадение.
 *
 * Сравнивает имя без учёта регистра и лишних пробелов. При отсутствии
 * или нескольких совпадениях возвращает null.
 */
export function uniqueIdentityMatch(name, choices) {
  const matches = choices.filter(item=>nameKey(item.reviewer) === nameKey(name));
  return matches.length === 1 ? matches[0] : null;
}
