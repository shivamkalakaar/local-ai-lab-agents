/* Theme button of the lessons and reports. It saves the same choice as the website (localStorage "theme"). */
(function () {
  "use strict";
  var root = document.documentElement, button = document.querySelector(".lab-theme"), system = window.matchMedia("(prefers-color-scheme: dark)");
  if (!button) return;
  var current = function () { return root.getAttribute("data-theme") || (system.matches ? "dark" : "light"); };
  var label = function () { button.setAttribute("aria-label", current() === "dark" ? "Switch to light theme" : "Switch to dark theme"); };
  button.addEventListener("click", function () {
    var next = current() === "dark" ? "light" : "dark";
    root.setAttribute("data-theme", next);
    try { localStorage.setItem("theme", next); } catch (e) {}
    label();
  });
  if (system.addEventListener) system.addEventListener("change", label);
  label();
})();
