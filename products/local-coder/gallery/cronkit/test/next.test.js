import assert from 'node:assert/strict';
import { test } from 'node:test';

import { nextAfter, parse, Schedule } from '../src/index.js';

const at = (iso) => new Date(iso);
const next = (expression, iso) => nextAfter(parse(expression), at(iso))?.toISOString() ?? null;

test('every minute', () => {
  assert.equal(next('* * * * *', '2026-03-06T10:15:42Z'), '2026-03-06T10:16:00.000Z');
});

test('the next run is strictly after the given time', () => {
  assert.equal(next('30 9 * * *', '2026-03-06T09:30:00Z'), '2026-03-07T09:30:00.000Z');
  assert.equal(next('30 9 * * *', '2026-03-06T09:29:59Z'), '2026-03-06T09:30:00.000Z');
});

test('rolls over hours, days, months and years', () => {
  assert.equal(next('0 * * * *', '2026-03-06T23:10:00Z'), '2026-03-07T00:00:00.000Z');
  assert.equal(next('0 0 1 * *', '2026-03-06T10:00:00Z'), '2026-04-01T00:00:00.000Z');
  assert.equal(next('0 0 1 1 *', '2026-03-06T10:00:00Z'), '2027-01-01T00:00:00.000Z');
});

test('weekdays', () => {
  // 2026-03-06 is a Friday.
  assert.equal(next('0 9 * * MON-FRI', '2026-03-06T10:00:00Z'), '2026-03-09T09:00:00.000Z');
  assert.equal(next('0 9 * * 0', '2026-03-06T10:00:00Z'), '2026-03-08T09:00:00.000Z');
});

test('day-of-month and day-of-week together match either', () => {
  // The 13th, or any Friday.
  assert.equal(next('0 0 13 * 5', '2026-03-07T00:00:00Z'), '2026-03-13T00:00:00.000Z');
  assert.equal(next('0 0 13 * 5', '2026-03-13T00:00:00Z'), '2026-03-20T00:00:00.000Z');
});

test('months without the day are skipped', () => {
  assert.equal(next('0 12 31 * *', '2026-04-01T00:00:00Z'), '2026-05-31T12:00:00.000Z');
  assert.equal(next('0 0 29 2 *', '2026-03-01T00:00:00Z'), '2028-02-29T00:00:00.000Z');
});

test('impossible dates return null', () => {
  assert.equal(next('0 0 30 2 *', '2026-03-01T00:00:00Z'), null);
});

test('upcoming', () => {
  const runs = new Schedule('0 9,17 * * *').upcoming(3, at('2026-03-06T12:00:00Z'));
  assert.deepEqual(
    runs.map((d) => d.toISOString()),
    ['2026-03-06T17:00:00.000Z', '2026-03-07T09:00:00.000Z', '2026-03-07T17:00:00.000Z'],
  );
});

test('matches', () => {
  const s = new Schedule('15 10 * * *');
  assert.equal(s.matches(at('2026-03-06T10:15:00Z')), true);
  assert.equal(s.matches(at('2026-03-06T10:16:00Z')), false);
});

test('invalid dates are rejected', () => {
  assert.throws(() => nextAfter(parse('* * * * *'), new Date('nope')), TypeError);
});

test('next runs of schedules with step values', () => {
  assert.equal(next('*/15 9-17 * * 1-5', '2026-03-06T17:50:00Z'), '2026-03-09T09:00:00.000Z');
  assert.equal(next('0 */6 * * *', '2026-03-06T07:00:00Z'), '2026-03-06T12:00:00.000Z');
  const runs = new Schedule('*/20 * * * *').upcoming(4, at('2026-03-06T10:41:00Z'));
  assert.deepEqual(
    runs.map((d) => d.toISOString().slice(11, 16)),
    ['11:00', '11:20', '11:40', '12:00'],
  );
});
