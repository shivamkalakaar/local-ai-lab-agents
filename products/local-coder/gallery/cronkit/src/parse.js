import { CronSyntaxError, FIELDS, MACROS } from './fields.js';

/**
 * Parse a five-field cron expression ("minute hour day-of-month month day-of-week")
 * or one of the @macros. Returns one field spec per field:
 *
 *   { text, wildcard, values }
 *
 * `text` is the field as written, `wildcard` is true for a bare "*", and `values` is
 * the sorted list of every value the field matches.
 */
export function parse(expression) {
  if (typeof expression !== 'string') {
    throw new TypeError('cron expression must be a string');
  }
  const source = expression.trim();
  const expanded = MACROS[source.toLowerCase()] ?? source;
  const parts = expanded.split(/\s+/).filter(Boolean);
  if (parts.length !== FIELDS.length) {
    throw new CronSyntaxError(`expected ${FIELDS.length} fields but found ${parts.length}`, {
      expression: source,
    });
  }
  const schedule = { source };
  FIELDS.forEach((field, i) => {
    schedule[field.name] = parseField(parts[i], field, source);
  });
  return schedule;
}

export function parseField(text, field, expression = text) {
  const values = new Set();
  for (const item of text.split(',')) {
    if (item === '') {
      throw new CronSyntaxError(`empty list item in ${field.label} field`, { expression, field: field.name });
    }
    for (const value of parseItem(item, field, expression)) {
      values.add(field.name === 'dayOfWeek' && value === 7 ? 0 : value);
    }
  }
  return {
    text,
    wildcard: text === '*',
    values: [...values].sort((a, b) => a - b),
  };
}

function parseItem(item, field, expression) {
  if (item === '*') {
    return range(field.min, field.max);
  }
  const dash = item.indexOf('-', 1);
  if (dash !== -1) {
    const start = parseValue(item.slice(0, dash), field, expression);
    const end = parseValue(item.slice(dash + 1), field, expression);
    if (end < start) {
      throw new CronSyntaxError(`range ${item} in ${field.label} field runs backwards`, {
        expression,
        field: field.name,
      });
    }
    return range(start, end);
  }
  return [parseValue(item, field, expression)];
}

function parseValue(token, field, expression) {
  if (field.names) {
    const index = field.names.indexOf(token.toUpperCase());
    if (index !== -1) {
      return index + field.min;
    }
  }
  if (!/^\d+$/.test(token)) {
    throw new CronSyntaxError(`invalid ${field.label} value "${token}"`, { expression, field: field.name });
  }
  const value = Number(token);
  if (value < field.min || value > field.max) {
    throw new CronSyntaxError(
      `${field.label} value ${value} is outside ${field.min}-${field.max}`,
      { expression, field: field.name },
    );
  }
  return value;
}

export function range(start, end) {
  const out = [];
  for (let v = start; v <= end; v += 1) {
    out.push(v);
  }
  return out;
}
