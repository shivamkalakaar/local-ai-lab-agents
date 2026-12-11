import { DAY_NAMES, FIELD_BY_NAME, MONTH_NAMES } from './fields.js';

const pad = (n) => String(n).padStart(2, '0');

export function joinAnd(items) {
  if (items.length <= 1) {
    return items.join('');
  }
  return `${items.slice(0, -1).join(', ')} and ${items[items.length - 1]}`;
}

/** Group sorted numbers into [first, last] runs of consecutive values. */
export function runs(values) {
  const out = [];
  for (const value of values) {
    const last = out[out.length - 1];
    if (last && value === last[1] + 1) {
      last[1] = value;
    } else {
      out.push([value, value]);
    }
  }
  return out;
}

/**
 * Describe the values of one field.
 *   [9..17]        -> "every hour from 9 through 17"
 *   [0, 30]        -> "minute 0 and 30"
 *   [1, 2, 3, 5]   -> "hour 1 through 3 and 5"
 * Named fields (months, weekdays) leave the unit out of plain lists: "Monday and Friday".
 */
function listPhrase(spec, field, label = String) {
  const groups = runs(spec.values);
  if (groups.length === 1 && groups[0][1] - groups[0][0] >= 2) {
    const [first, last] = groups[0];
    return `every ${field.label} from ${label(first)} through ${label(last)}`;
  }
  const items = [];
  for (const [first, last] of groups) {
    if (last - first >= 2) {
      items.push(`${label(first)} through ${label(last)}`);
    } else {
      for (let v = first; v <= last; v += 1) {
        items.push(label(v));
      }
    }
  }
  return field.names ? joinAnd(items) : `${field.label} ${joinAnd(items)}`;
}

function timePhrase(minute, hour) {
  if (minute.values.length === 1 && hour.values.length === 1) {
    return `At ${pad(hour.values[0])}:${pad(minute.values[0])}`;
  }
  const minutes = minute.wildcard ? 'every minute' : listPhrase(minute, FIELD_BY_NAME.minute);
  if (hour.wildcard) {
    return `At ${minutes}`;
  }
  return `At ${minutes} past ${listPhrase(hour, FIELD_BY_NAME.hour)}`;
}

function dayPhrase(dayOfMonth, dayOfWeek) {
  const parts = [];
  if (!dayOfMonth.wildcard) {
    parts.push(`on ${listPhrase(dayOfMonth, FIELD_BY_NAME.dayOfMonth)}`);
  }
  if (!dayOfWeek.wildcard) {
    parts.push(`on ${listPhrase(dayOfWeek, FIELD_BY_NAME.dayOfWeek, (d) => DAY_NAMES[d])}`);
  }
  return parts.join(' or ');
}

function monthPhrase(month) {
  if (month.wildcard) {
    return '';
  }
  return `in ${listPhrase(month, FIELD_BY_NAME.month, (m) => MONTH_NAMES[m - 1])}`;
}

/** An English description of a parsed schedule, e.g. "At 09:30 on every day-of-week from Monday through Friday." */
export function describe(schedule) {
  const parts = [
    timePhrase(schedule.minute, schedule.hour),
    dayPhrase(schedule.dayOfMonth, schedule.dayOfWeek),
    monthPhrase(schedule.month),
  ];
  return `${parts.filter(Boolean).join(' ')}.`;
}
