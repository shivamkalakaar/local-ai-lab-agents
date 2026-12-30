/* The recorded examples on the Demos page: the choice of a Legal RAG question, its citations, and the versions of a repaired page. */
(function () {
  "use strict";

  function each(list, run) { Array.prototype.forEach.call(list, run); }

  /* ---------- Tabs: arrow keys move, only the chosen one is in the tab order ---------- */
  function tabs(bar, choose) {
    var items = bar.querySelectorAll("a");
    function pick(item, focus) {
      each(items, function (other) {
        other.setAttribute("aria-selected", other === item);
        other.tabIndex = other === item ? 0 : -1;
      });
      if (focus) item.focus();
      choose(item.getAttribute("href").slice(1));
    }
    bar.setAttribute("role", "tablist");
    each(items, function (item, i) {
      var panel = document.getElementById(item.getAttribute("href").slice(1));
      item.setAttribute("role", "tab");
      item.setAttribute("aria-controls", panel.id);
      panel.setAttribute("role", "tabpanel");
      item.addEventListener("click", function (event) { event.preventDefault(); pick(item, true); });
      item.addEventListener("keydown", function (event) {
        var to = { ArrowRight: i + 1, ArrowDown: i + 1, ArrowLeft: i - 1, ArrowUp: i - 1, Home: 0, End: items.length - 1, " ": i }[event.key];
        if (to === undefined) return;
        event.preventDefault();
        pick(items[(to + items.length) % items.length], true);
      });
    });
    pick(items[0], false);
  }

  /* ---------- Local Coder: the same page before and after a repair ---------- */
  each(document.querySelectorAll(".live[data-switch]"), function (live) {
    live.classList.add("ready");
    tabs(live.querySelector(".live-tabs"), function (id) {
      each(live.querySelectorAll(".live-page"), function (page) { page.classList.toggle("on", page.id === id); });
    });
  });

  /* ---------- Legal RAG ---------- */
  var rag = document.getElementById("legal-examples");
  if (rag) {
    var said = rag.querySelector(".rag-said"), narrow = window.matchMedia("(max-width: 860px)");

    var showSource = function (panel, id) {
      each(panel.querySelectorAll(".rag-source"), function (source) { source.classList.toggle("on", source.id === id); });
      each(panel.querySelectorAll(".rag-cites a"), function (link) {
        if (link.getAttribute("href") === "#" + id) link.setAttribute("aria-current", "true"); else link.removeAttribute("aria-current");
      });
      var reader = panel.querySelector(".rag-source.on .rag-reader");
      if (reader) reader.scrollTop = reader.querySelector("mark").offsetTop - 60;
      return reader;
    };

    /* On narrow screens long passages are cut to four lines; a button shows them in full. */
    each(rag.querySelectorAll(".rag-list"), function (list) {
      var more = document.createElement("button");
      more.type = "button";
      more.className = "rag-more";
      more.textContent = "Show the full passages";
      more.setAttribute("aria-expanded", "false");
      more.addEventListener("click", function () {
        var open = list.classList.toggle("open");
        more.setAttribute("aria-expanded", open);
        more.textContent = open ? "Shorten the passages" : "Show the full passages";
      });
      list.appendChild(more);
    });
    rag.classList.add("ready");

    tabs(rag.querySelector(".rag-tabs"), function (id) {
      each(rag.querySelectorAll(".rag-panel"), function (panel) { panel.classList.toggle("on", panel.id === id); });
      var panel = document.getElementById(id), first = panel.querySelector(".rag-source");
      if (first) showSource(panel, first.id);
    });

    rag.addEventListener("click", function (event) {
      var link = event.target.closest(".rag-cites a, .rag-back a");
      if (!link) return;
      event.preventDefault();
      var panel = link.closest(".rag-panel"), current;
      if (link.closest(".rag-back")) {
        current = panel.querySelector('.rag-cites a[data-from="true"]') || panel.querySelector('.rag-cites a[aria-current="true"]');
        current.focus({ preventScroll: true });
        current.closest("li").scrollIntoView({ block: "center" });
        return;
      }
      each(panel.querySelectorAll(".rag-cites a"), function (other) { other.removeAttribute("data-from"); });
      link.setAttribute("data-from", "true");
      showSource(panel, link.getAttribute("href").slice(1));
      var heading = panel.querySelector(".rag-source.on h5");
      if (narrow.matches) {
        heading.focus({ preventScroll: true });
        heading.closest("div").scrollIntoView({ block: "start" });
      } else {
        said.textContent = "Opened source " + heading.textContent;
      }
    });
  }
})();
