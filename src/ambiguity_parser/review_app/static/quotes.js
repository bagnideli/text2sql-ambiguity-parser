/**
 * Перевести DOM-выделение в координаты корпуса [start, end).
 * Браузер считает смещения в UTF-16, Python — в кодовых точках Unicode.
 * Array.from учитывает это различие для символов вне BMP, например emoji.
 * Комбинируемые символы остаются отдельными кодовыми точками, как и в Python.
 */
export function selectionOffsets(container, selection = window.getSelection()) {
  if (!selection || !selection.rangeCount || selection.isCollapsed) return null;
  const range = selection.getRangeAt(0);
  if (!container.contains(range.startContainer) || !container.contains(range.endContainer)) return null;
  // Диапазон от начала контейнера работает и при наличии вложенного <mark>.
  const before = document.createRange();
  before.selectNodeContents(container);
  before.setEnd(range.startContainer, range.startOffset);
  const start = Array.from(before.toString()).length;
  const text = range.toString();
  return {start, end: start + Array.from(text).length, text};
}

/** Срез по кодовым точкам Unicode; обычный String.slice использует смещения UTF-16. */
export function slicePoints(text, start, end) {
  return Array.from(text).slice(start, end).join("");
}
