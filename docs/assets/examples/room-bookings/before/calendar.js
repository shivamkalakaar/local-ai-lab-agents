// Dates are kept as text in the form "2026-11-12".
const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
const WEEKDAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];

function dateKey(year, month, day) {
  return `${year}-${String(month + 1).padStart(2, "0")}-${String(day).padStart(2, "0")}`;
}

// The cells of one month for a calendar whose weeks begin on Monday: null for an empty cell, else the day.
function monthCells(year, month) {
  const firstWeekday = new Date(year, month, 1).getDay();
  const daysInMonth = new Date(year, month + 1, 0).getDate();
  const cells = [];
  for (let i = 1; i < firstWeekday; i++) cells.push(null);
  for (let day = 1; day <= daysInMonth; day++) cells.push(day);
  return cells;
}

function longDate(key) {
  const [year, month, day] = key.split("-").map(Number);
  return `${WEEKDAYS[new Date(year, month - 1, day).getDay()]}, ${day} ${MONTHS[month - 1]} ${year}`;
}
