import { describe } from './describe.js';
import { matches, nextAfter, upcoming } from './next.js';
import { parse } from './parse.js';

/** A parsed cron expression with convenience methods. Times are UTC. */
export class Schedule {
  constructor(expression) {
    this.expression = expression.trim();
    this.fields = parse(expression);
  }

  static isValid(expression) {
    try {
      parse(expression);
      return true;
    } catch {
      return false;
    }
  }

  matches(date) {
    return matches(this.fields, date);
  }

  next(after = new Date()) {
    return nextAfter(this.fields, after);
  }

  upcoming(count, after = new Date()) {
    return upcoming(this.fields, count, after);
  }

  describe() {
    return describe(this.fields);
  }

  toString() {
    return this.expression;
  }

  toJSON() {
    return { expression: this.expression, description: this.describe() };
  }
}
