import assert from 'node:assert/strict';
import { test } from 'node:test';

import { describe, parse, Schedule } from '../src/index.js';

const text = (expression) => describe(parse(expression));

test('minutes and hours', () => {
  assert.equal(text('* * * * *'), 'At every minute.');
  assert.equal(text('5 * * * *'), 'At minute 5.');
  assert.equal(text('0,15,30,45 * * * *'), 'At minute 0, 15, 30 and 45.');
  assert.equal(text('0 9 * * *'), 'At 09:00.');
  assert.equal(text('0 9,17 * * *'), 'At minute 0 past hour 9 and 17.');
  assert.equal(text('15 9-17 * * *'), 'At minute 15 past every hour from 9 through 17.');
  assert.equal(text('* 9 * * *'), 'At every minute past hour 9.');
  assert.equal(text('0 1-3,5 * * *'), 'At minute 0 past hour 1 through 3 and 5.');
  assert.equal(text('10-12 * * * *'), 'At every minute from 10 through 12.');
});

test('days', () => {
  assert.equal(text('30 9 * * 1-5'), 'At 09:30 on every day-of-week from Monday through Friday.');
  assert.equal(text('0 0 * * 0,6'), 'At 00:00 on Sunday and Saturday.');
  assert.equal(text('0 0 1,15 * *'), 'At 00:00 on day-of-month 1 and 15.');
  assert.equal(text('0 0 1 * MON'), 'At 00:00 on day-of-month 1 or on Monday.');
});

test('months', () => {
  assert.equal(text('0 12 * JAN,JUL *'), 'At 12:00 in January and July.');
  assert.equal(text('0 8 * 3-5 *'), 'At 08:00 in every month from March through May.');
  assert.equal(text('0 8 1 12 *'), 'At 08:00 on day-of-month 1 in December.');
});

test('macros', () => {
  assert.equal(text('@hourly'), 'At minute 0.');
  assert.equal(text('@weekly'), 'At 00:00 on Sunday.');
});

test('Schedule.describe and toJSON', () => {
  const s = new Schedule(' 0 18 * * FRI ');
  assert.equal(s.describe(), 'At 18:00 on Friday.');
  assert.deepEqual(s.toJSON(), { expression: '0 18 * * FRI', description: 'At 18:00 on Friday.' });
  assert.equal(String(s), '0 18 * * FRI');
});

test('step values', () => {
  assert.equal(text('*/15 * * * *'), 'At every 15th minute.');
  assert.equal(text('*/21 * * * *'), 'At every 21st minute.');
  assert.equal(text('5/20 * * * *'), 'At every 20th minute from 5 through 59.');
  assert.equal(text('0 */2 * * *'), 'At minute 0 past every 2nd hour.');
  assert.equal(text('0 */12 * * *'), 'At minute 0 past every 12th hour.');
  assert.equal(text('30 9-17/4 * * *'), 'At minute 30 past every 4th hour from 9 through 17.');
  assert.equal(text('0 0 */3 * *'), 'At 00:00 on every 3rd day-of-month.');
  assert.equal(text('0 9 * * 1-5/2'), 'At 09:00 on every 2nd day-of-week from Monday through Friday.');
  assert.equal(text('0 6 1 */6 *'), 'At 06:00 on day-of-month 1 in every 6th month.');
});
