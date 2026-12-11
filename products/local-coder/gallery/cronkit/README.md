# cronkit

Parse, describe and schedule five-field cron expressions (`minute hour day-of-month month day-of-week`).
No dependencies. All times are UTC.

```js
import { Schedule } from 'cronkit';

const s = new Schedule('30 9 * * MON-FRI');
s.describe();                                   // 'At 09:30 on every day-of-week from Monday through Friday.'
s.next(new Date('2026-03-06T10:00:00Z'));       // 2026-03-09T09:30:00.000Z
```

Supported today: `*`, single values, lists (`1,15`), ranges (`9-17`), month and weekday names (`JAN`, `MON-FRI`),
`7` for Sunday, and the macros `@yearly`, `@monthly`, `@weekly`, `@daily`, `@hourly`.

- `src/parse.js`: expression to field specs
- `src/next.js`: next run times
- `src/describe.js`: English descriptions
- `src/schedule.js`: the `Schedule` class

Run the tests with `node --test` (Node 22 or later).
