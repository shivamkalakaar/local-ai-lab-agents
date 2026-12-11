import assert from 'node:assert/strict';
import { test } from 'node:test';

import { CronSyntaxError, parse, Schedule } from '../src/index.js';

const values = (expression, field) => parse(expression)[field].values;

test('wildcards expand to the whole field', () => {
  const s = parse('* * * * *');
  assert.equal(s.minute.values.length, 60);
  assert.equal(s.hour.values.length, 24);
  assert.deepEqual(s.dayOfMonth.values.slice(0, 3), [1, 2, 3]);
  assert.deepEqual(s.month.values, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
  assert.deepEqual(s.dayOfWeek.values, [0, 1, 2, 3, 4, 5, 6]);
  assert.equal(s.minute.wildcard, true);
});

test('single values, lists and ranges', () => {
  assert.deepEqual(values('5 * * * *', 'minute'), [5]);
  assert.deepEqual(values('0,30,15 * * * *', 'minute'), [0, 15, 30]);
  assert.deepEqual(values('0 9-12 * * *', 'hour'), [9, 10, 11, 12]);
  assert.deepEqual(values('0 1-3,8,10-11 * * *', 'hour'), [1, 2, 3, 8, 10, 11]);
  assert.equal(parse('0 9-12 * * *').hour.wildcard, false);
});

test('month and weekday names', () => {
  assert.deepEqual(values('0 0 1 jan,Jul *', 'month'), [1, 7]);
  assert.deepEqual(values('0 0 * MAR-MAY *', 'month'), [3, 4, 5]);
  assert.deepEqual(values('0 9 * * MON-FRI', 'dayOfWeek'), [1, 2, 3, 4, 5]);
});

test('7 is Sunday', () => {
  assert.deepEqual(values('0 0 * * 7', 'dayOfWeek'), [0]);
  assert.deepEqual(values('0 0 * * 5-7', 'dayOfWeek'), [0, 5, 6]);
});

test('macros', () => {
  assert.deepEqual(values('@hourly', 'minute'), [0]);
  assert.equal(parse('@hourly').hour.wildcard, true);
  assert.deepEqual(values('@weekly', 'dayOfWeek'), [0]);
  assert.equal(parse('  @DAILY ').source, '@DAILY');
});

test('extra whitespace between fields is fine', () => {
  assert.deepEqual(values('  0   12  *  *   * ', 'hour'), [12]);
});

test('syntax errors', () => {
  const bad = [
    '* * * *',
    '* * * * * *',
    '60 * * * *',
    '* 24 * * *',
    '* * 0 * *',
    '* * * 13 *',
    '* * * * 8',
    '5-1 * * * *',
    '1,,2 * * * *',
    'a * * * *',
    '-1 * * * *',
    '* * * FOO *',
  ];
  for (const expression of bad) {
    assert.throws(() => parse(expression), CronSyntaxError, expression);
  }
  assert.throws(() => parse(42), TypeError);
});

test('errors name the expression and the field', () => {
  try {
    parse('0 25 * * *');
    assert.fail('expected a syntax error');
  } catch (error) {
    assert.ok(error instanceof CronSyntaxError);
    assert.equal(error.field, 'hour');
    assert.match(error.message, /hour value 25 is outside 0-23/);
    assert.match(error.message, /"0 25 \* \* \*"/);
  }
});

test('Schedule.isValid', () => {
  assert.equal(Schedule.isValid('30 4 1,15 * 5'), true);
  assert.equal(Schedule.isValid('30 4 1,15 *'), false);
});

test('step values', () => {
  assert.deepEqual(values('*/15 * * * *', 'minute'), [0, 15, 30, 45]);
  assert.deepEqual(values('0-30/10 * * * *', 'minute'), [0, 10, 20, 30]);
  assert.deepEqual(values('5/20 * * * *', 'minute'), [5, 25, 45]);
  assert.deepEqual(values('0 9-17/4 * * *', 'hour'), [9, 13, 17]);
  assert.deepEqual(values('0 0 */10 * *', 'dayOfMonth'), [1, 11, 21, 31]);
  assert.deepEqual(values('0 0 * */3 *', 'month'), [1, 4, 7, 10]);
  assert.deepEqual(values('0 0 * * MON-FRI/2', 'dayOfWeek'), [1, 3, 5]);
  assert.deepEqual(values('0,*/20 * * * *', 'minute'), [0, 20, 40]);
  assert.equal(parse('*/15 * * * *').minute.wildcard, false);
});

test('bad step values are rejected with a clear message', () => {
  for (const expression of ['*/0 * * * *', '*/x * * * *', '1-5/ * * * *', '*/5/2 * * * *', '0 */-2 * * *']) {
    assert.throws(() => parse(expression), CronSyntaxError, expression);
  }
  assert.throws(() => parse('*/0 * * * *'), /step/);
  assert.throws(() => parse('0 */x * * *'), /step/);
});
