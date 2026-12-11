// Finding run times. All times are UTC; a schedule fires at second 0 of a matching minute.

const MINUTE = 60 * 1000;
// Far enough ahead to reach the next 29 February, plus a margin.
const SEARCH_LIMIT = 5 * 366 * 24 * 60 * MINUTE;

/**
 * True when the day of `date` satisfies the day-of-month and day-of-week fields.
 * As in Vixie cron, when both fields are restricted a day matches if either one does.
 */
export function dayMatches(schedule, date) {
  const { dayOfMonth, dayOfWeek } = schedule;
  const domMatch = dayOfMonth.values.includes(date.getUTCDate());
  const dowMatch = dayOfWeek.values.includes(date.getUTCDay());
  if (!dayOfMonth.wildcard && !dayOfWeek.wildcard) {
    return domMatch || dowMatch;
  }
  return domMatch && dowMatch;
}

export function matches(schedule, date) {
  return (
    schedule.minute.values.includes(date.getUTCMinutes()) &&
    schedule.hour.values.includes(date.getUTCHours()) &&
    schedule.month.values.includes(date.getUTCMonth() + 1) &&
    dayMatches(schedule, date)
  );
}

/** The first run strictly after `after`, or null if there is none within five years. */
export function nextAfter(schedule, after) {
  if (!(after instanceof Date) || Number.isNaN(after.getTime())) {
    throw new TypeError('nextAfter needs a valid Date');
  }
  const date = new Date(after.getTime());
  date.setUTCSeconds(0, 0);
  date.setUTCMinutes(date.getUTCMinutes() + 1);
  const limit = after.getTime() + SEARCH_LIMIT;

  while (date.getTime() <= limit) {
    if (!schedule.month.values.includes(date.getUTCMonth() + 1)) {
      date.setUTCMonth(date.getUTCMonth() + 1, 1);
      date.setUTCHours(0, 0, 0, 0);
      continue;
    }
    if (!dayMatches(schedule, date)) {
      date.setUTCDate(date.getUTCDate() + 1);
      date.setUTCHours(0, 0, 0, 0);
      continue;
    }
    if (!schedule.hour.values.includes(date.getUTCHours())) {
      date.setUTCHours(date.getUTCHours() + 1, 0, 0, 0);
      continue;
    }
    if (!schedule.minute.values.includes(date.getUTCMinutes())) {
      date.setUTCMinutes(date.getUTCMinutes() + 1, 0, 0);
      continue;
    }
    return date;
  }
  return null;
}

/** The next `count` runs after `after`. Stops early if the schedule never fires again. */
export function upcoming(schedule, count, after) {
  const runs = [];
  let cursor = after;
  while (runs.length < count) {
    const next = nextAfter(schedule, cursor);
    if (next === null) {
      break;
    }
    runs.push(next);
    cursor = next;
  }
  return runs;
}
