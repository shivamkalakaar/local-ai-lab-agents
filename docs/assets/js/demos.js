/* Starts and follows the hosted sessions on the Demos page. One block per product: Local Coder and Legal RAG. */
(function () {
  "use strict";

  var DEMOS_PAGE = "https://shivamkalakaar.github.io/local-ai-lab-agents/demos.html";
  var MAX_ZIP = 10485760; /* 10 MB */

  function store(key, value) {
    try { if (value) sessionStorage.setItem(key, value); else sessionStorage.removeItem(key); } catch (e) {}
  }
  function stored(key) { try { return sessionStorage.getItem(key) || ""; } catch (e) { return ""; } }

  function start(card, options) {
    var broker = card.getAttribute("data-broker"), key = card.getAttribute("data-key");
    var form = card.querySelector("form"), status = card.querySelector(".form-status");
    var open = card.querySelector(".demo-open"), end = card.querySelector(".demo-end");
    var session = null, timer = null, task = "";

    function say(text, isError) {
      status.textContent = text;
      status.classList.toggle("is-error", !!isError);
    }

    async function call(path, body) {
      var init = {};
      if (body instanceof FormData) init = { method: "POST", body: body };
      else if (body) init = { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
      var response = await fetch(broker + path, init);
      var data = await response.json().catch(function () { return {}; });
      if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "The demo service did not respond.");
      return data;
    }

    function finish(text, isError) {
      clearTimeout(timer); session = null; task = "";
      store(key, ""); store(key + "-task", "");
      open.hidden = end.hidden = true; form.hidden = false;
      say(text, isError);
    }

    async function follow() {
      try {
        var s = await call("/api/status?session=" + encodeURIComponent(session));
        if (s.state === "ended") return finish("The session has ended.");
        if (s.state.indexOf("failed") === 0) {
          var reason = (s.detail || s.state.slice(7)).trim();
          await call("/api/end", { session: session }).catch(function () {});
          return finish((reason ? reason.replace(/[.]?$/, ". ") : "The session could not be started. ") + "The session was ended.", true);
        }
        say((options.stages[s.state] || "Starting the session.") +
          (s.remaining_seconds ? " Time remaining: " + Math.ceil(s.remaining_seconds / 60) + " min." : ""));
        if (s.url) { open.href = s.url + (task ? "&task=" + encodeURIComponent(task) : ""); open.hidden = false; }
        end.hidden = false;
      } catch (error) { say(error.message, true); }
      timer = setTimeout(follow, 4000);
    }

    form.addEventListener("submit", async function (event) {
      event.preventDefault();
      var request = options.request(form);
      if (typeof request === "string") return say(request, true);
      task = request.task || "";
      say("Checking the invite code.");
      try {
        session = (await call("/api/start", request.body)).session;
        store(key, session); store(key + "-task", task); form.hidden = true;
        if (request.archive) {
          say("Uploading the archive.");
          var data = new FormData(); data.append("archive", request.archive);
          await call("/api/upload?session=" + encodeURIComponent(session), data);
        }
        follow();
      } catch (error) {
        if (session) { await call("/api/end", { session: session }).catch(function () {}); return finish(error.message, true); }
        say(error.message, true);
      }
    });

    end.addEventListener("click", async function () {
      try { await call("/api/end", { session: session }); } catch (e) {}
      finish("The session has ended.");
    });

    call("/api/health").then(function (h) {
      if (h.paused) { form.hidden = true; say("The demo is paused until the next calendar month."); }
    }).catch(function () {
      /* The service answers only the lab's own addresses. Elsewhere, lead to the page that can reach it. */
      if (DEMOS_PAGE.indexOf(location.origin + "/") === 0) return say("The demo service is not responding.", true);
      form.hidden = true;
      open.href = DEMOS_PAGE + "#" + card.getAttribute("data-place");
      open.hidden = false;
      say("Sessions start on the demo page of the lab.");
    });

    session = stored(key); task = stored(key + "-task");
    if (session) { form.hidden = true; follow(); }
  }

  /* ---------- Local Coder ---------- */
  var coder = document.getElementById("start-local-coder");
  if (coder) {
    var tasks = JSON.parse(document.getElementById("demo-tasks").textContent);
    var kind = function () { return coder.querySelector('input[name="source"]:checked').value; };
    var show = function () {
      coder.querySelectorAll("[data-for]").forEach(function (el) { el.hidden = el.getAttribute("data-for").split(" ").indexOf(kind()) < 0; });
    };
    coder.querySelectorAll('input[name="source"]').forEach(function (radio) { radio.addEventListener("change", show); });
    show();
    start(coder, {
      stages: {
        scheduling: "Allocating a GPU.", loading: "Loading the model onto the GPU (about one minute).",
        "model-ready": "Preparing the workspace.", preparing: "Preparing the workspace.",
        "starting-ui": "Starting the workspace.", ready: "The workspace is ready."
      },
      request: function (form) {
        var source = { kind: kind() }, body = { code: form.elements.code.value, source: source, test_command: "" }, archive = null, task = "";
        if (source.kind === "gallery") { source.slug = form.elements.challenge.value; task = tasks[source.slug] || ""; }
        if (source.kind === "github") {
          source.url = form.elements.github.value.trim();
          if (!/^https:\/\/github[.]com\/[^/]+\/[^/]+/.test(source.url)) return "Enter an address of the form https://github.com/owner/repository.";
        }
        if (source.kind === "zip") {
          archive = form.elements.archive.files[0];
          if (!archive) return "Select a zip archive.";
          if (archive.size > MAX_ZIP) return "The archive exceeds 10 MB.";
        }
        if (source.kind === "github" || source.kind === "zip") body.test_command = form.elements.test.value.trim();
        return { body: body, archive: archive, task: task };
      }
    });
  }

  /* ---------- Legal RAG ---------- */
  var legal = document.getElementById("start-legal-rag");
  if (legal) {
    start(legal, {
      stages: {
        scheduling: "Allocating a GPU.", "loading-index": "Loading the documents.",
        "search-ready": "Search is available. The answer model is still loading.",
        "model-ready": "Starting answer mode.", ready: "Search and answers are available."
      },
      request: function (form) { return { body: { code: form.elements.code.value } }; }
    });
  }
})();
