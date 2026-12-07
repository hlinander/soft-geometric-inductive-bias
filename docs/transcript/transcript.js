"use strict";

const video = document.getElementById("recording");
const chapters = Array.from(document.querySelectorAll(".chapters a[data-start]"));
const jumps = document.querySelectorAll("button[data-seek]");

function highlightChapter() {
  const current = chapters.filter(link => Number(link.dataset.start) <= video.currentTime).pop();
  for (const link of chapters) {
    if (link === current) link.setAttribute("aria-current", "time");
    else link.removeAttribute("aria-current");
  }
}

function playFrom(seconds) {
  // Wait for metadata on browsers that defer loading media until interaction.
  function seek() {
    video.currentTime = seconds;
    highlightChapter();
  }
  if (video.readyState >= HTMLMediaElement.HAVE_METADATA) seek();
  else video.addEventListener("loadedmetadata", seek, { once: true });
  video.play().catch(() => {
    // Native controls remain available if automatic playback is restricted.
    video.focus({ preventScroll: true });
  });
}

for (const button of jumps) {
  button.hidden = false;
  button.addEventListener("click", () => playFrom(Number(button.dataset.seek)));
}
for (const link of chapters) {
  link.addEventListener("click", event => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    playFrom(Number(link.dataset.start));
  });
}
video.addEventListener("timeupdate", highlightChapter);
video.addEventListener("seeked", highlightChapter);
highlightChapter();
