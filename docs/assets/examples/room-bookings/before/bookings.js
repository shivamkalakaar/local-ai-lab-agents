// All bookings of the room. Times are text such as "9:00"; a booking ends when the next one may start.
const bookings = [
  { date: "2026-11-12", from: "10:00", to: "11:00", name: "Design review" },
  { date: "2026-11-12", from: "13:00", to: "14:30", name: "Interview" },
  { date: "2026-11-12", from: "9:00", to: "9:30", name: "Team meeting" },
  { date: "2026-11-24", from: "15:00", to: "16:00", name: "Budget" },
  { date: "2026-12-03", from: "11:00", to: "12:00", name: "Planning" },
];

function minutes(time) {
  const [hour, minute] = time.split(":").map(Number);
  return hour * 60 + minute;
}

function bookingsOn(date) {
  return bookings.filter((b) => b.date === date).sort((a, b) => (a.from < b.from ? -1 : 1));
}

// The booking that is in the way of a new one, or undefined when the room is free.
function conflict(date, from, to) {
  const start = minutes(from), end = minutes(to);
  return bookingsOn(date).find((b) => {
    const startsInside = start >= minutes(b.from) && start < minutes(b.to);
    const endsInside = end > minutes(b.from) && end <= minutes(b.to);
    return startsInside || endsInside;
  });
}

function book(date, from, to, name) {
  if (minutes(to) <= minutes(from)) return { ok: false, reason: "The end must be after the start." };
  const other = conflict(date, from, to);
  if (other) return { ok: false, reason: `The room is taken from ${other.from} to ${other.to} (${other.name}).` };
  bookings.push({ date, from, to, name });
  return { ok: true };
}
