const $ = (id) => document.getElementById(id);
let year = 2026, month = 10, selected = "2026-11-12";

function showMonth() {
  $("month").textContent = `${MONTHS[month]} ${year}`;
  $("days").replaceChildren(...monthCells(year, month).map((day) => {
    if (day === null) return document.createElement("span");
    const key = dateKey(year, month, day), button = document.createElement("button");
    button.type = "button";
    button.textContent = day;
    button.setAttribute("aria-label", longDate(key));
    button.setAttribute("aria-pressed", key === selected);
    button.classList.toggle("busy", bookingsOn(key).length > 0);
    button.addEventListener("click", () => { selected = key; say(""); show(); });
    return button;
  }));
}

function showDay() {
  $("day").textContent = longDate(selected);
  const rows = bookingsOn(selected).map((b) => {
    const row = document.createElement("li"), time = document.createElement("time"), name = document.createElement("span");
    time.textContent = `${b.from} – ${b.to}`;
    name.textContent = b.name;
    row.append(time, name);
    return row;
  });
  if (!rows.length) {
    const row = document.createElement("li");
    row.className = "empty";
    row.textContent = "The room is free all day.";
    rows.push(row);
  }
  $("list").replaceChildren(...rows);
}

function show() { showMonth(); showDay(); }

function say(text, kind = "") {
  $("message").textContent = text;
  $("message").className = kind;
}

function move(step) {
  const first = new Date(year, month + step, 1);
  year = first.getFullYear();
  month = first.getMonth();
  showMonth();
}

for (let half = 16; half <= 36; half++) {
  const time = `${Math.floor(half / 2)}:${half % 2 ? "30" : "00"}`;
  $("from").add(new Option(time, time));
  $("to").add(new Option(time, time));
}
$("from").value = "9:30";
$("to").value = "12:00";
$("previous").addEventListener("click", () => move(-1));
$("next").addEventListener("click", () => move(1));
$("form").addEventListener("submit", (event) => {
  event.preventDefault();
  const result = book(selected, $("from").value, $("to").value, $("name").value.trim());
  if (!result.ok) return say(result.reason, "refused");
  $("name").value = "";
  say("The room is booked.", "done");
  show();
});
show();
