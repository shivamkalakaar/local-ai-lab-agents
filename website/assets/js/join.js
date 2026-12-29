/* =============================================================
   Get involved form: posts to a Google Apps Script web app,
   which appends a row to the sign-up Sheet.
   Setup: apps-script/README.md
   ============================================================= */
(function () {
  "use strict";

  var form = document.getElementById("join-form");
  if (!form) return;
  var done = document.getElementById("join-done");
  var status = form.querySelector(".form-status");
  var button = form.querySelector('button[type="submit"]');
  var linkedin = document.getElementById("linkedin");

  /* Any linkedin.com link, with or without https:// */
  var LINKEDIN = /^(https?:\/\/)?([\w-]+\.)?linkedin\.com\/\S+$/i;

  linkedin.addEventListener("input", function () {
    var v = linkedin.value.trim();
    linkedin.setCustomValidity(!linkedin.value || LINKEDIN.test(v) ? "" : "Enter your LinkedIn profile link, like linkedin.com/in/yourname");
  });

  function say(text, isError) {
    status.textContent = text;
    status.classList.toggle("is-error", !!isError);
  }

  /* Runs only once the browser's own checks (required, email format, LinkedIn rule) pass. */
  form.addEventListener("submit", function (e) {
    e.preventDefault();
    var data = new FormData(form);
    var url = linkedin.value.trim();
    data.set(linkedin.name, /^https?:\/\//i.test(url) ? url : "https://" + url);

    var label = button.textContent;
    button.disabled = true;
    button.textContent = "Sending…";
    say("");

    fetch(form.action, { method: "POST", body: data })
      .then(function (r) { return r.json(); })
      .then(function (res) {
        if (res.result !== "success") throw new Error(res.error || "error");
        form.hidden = true;
        done.hidden = false;
        done.focus();
      })
      .catch(function (err) {
        /* "Failed to fetch" = the web app couldn't be reached (deployment access isn't "Anyone");
           anything else is the error message returned by the Apps Script. */
        console.error("Sign-up form:", err.message);
        say("Something went wrong. Please try again in a minute.", true);
      })
      .then(function () {
        button.disabled = false;
        button.textContent = label;
      });
  });
})();
