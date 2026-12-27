(function () {
  try {
    var pref = localStorage.getItem("evidentia_theme");
    var systemDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
    var theme = pref === "dark" || pref === "light" ? pref : systemDark ? "dark" : "light";
    var savedAccent = localStorage.getItem("evidentia_accent");
    var accent = ["blue", "ocean", "plum", "ink"].indexOf(savedAccent) !== -1 ? savedAccent : "blue";
    document.documentElement.setAttribute("data-theme", theme);
    document.documentElement.setAttribute("data-accent", accent);
  } catch (e) {}
})();
