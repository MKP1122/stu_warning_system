// 导航高亮：根据当前路径标记激活项
(function () {
  var path = location.pathname;
  document.querySelectorAll("nav a").forEach(function (a) {
    if (a.getAttribute("href") === path) a.classList.add("active");
  });
})();
