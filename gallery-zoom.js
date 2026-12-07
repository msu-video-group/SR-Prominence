function setupGalleryZoom(gallery) {
  const lens = document.getElementById("gallery-lens");
  const canvas = lens.querySelector("canvas");
  const context = canvas.getContext("2d", { alpha: false });
  if (!context) return () => {};

  const size = 192;
  const gap = 16;
  let hover;
  let timer;

  function hide() {
    clearTimeout(timer);
    hover = null;
    lens.hidden = true;
  }

  function paint() {
    const { thumb, x, y, source, failed } = hover;
    const rect = thumb.getBoundingClientRect();
    const fit = Math.min(rect.width / thumb.naturalWidth, rect.height / thumb.naturalHeight);
    const fittedWidth = thumb.naturalWidth * fit;
    const fittedHeight = thumb.naturalHeight * fit;
    // Translate the pointer within the fitted image, excluding any letterboxing.
    const u = (x - rect.left - (rect.width - fittedWidth) / 2) / fittedWidth;
    const v = (y - rect.top - (rect.height - fittedHeight) / 2) / fittedHeight;
    if (u < 0 || u >= 1 || v < 0 || v >= 1) {
      lens.hidden = true;
      return;
    }

    const left = Math.max(0, x + gap + size <= window.innerWidth ? x + gap : x - gap - size);
    const top = Math.max(0, Math.min(y - size / 2, window.innerHeight - size));
    lens.style.transform = `translate(${left}px, ${top}px)`;
    lens.hidden = false;
    if (!source) {
      lens.dataset.state = failed ? "error" : "loading";
      return;
    }

    const { naturalWidth, naturalHeight } = source;
    const crop = Math.min(size, naturalWidth, naturalHeight);
    const cropX = Math.max(0, Math.min(u * naturalWidth - crop / 2, naturalWidth - crop));
    const cropY = Math.max(0, Math.min(v * naturalHeight - crop / 2, naturalHeight - crop));
    const pixels = Math.round(size * window.devicePixelRatio);
    if (canvas.width !== pixels || canvas.height !== pixels) {
      canvas.width = canvas.height = pixels;
    }
    context.drawImage(source, cropX, cropY, crop, crop, 0, 0, pixels, pixels);
    lens.dataset.state = "ready";
  }

  async function loadSource(currentHover) {
    const source = new Image();
    source.src = currentHover.thumb.dataset.zoomSrc;
    try {
      await source.decode();
      currentHover.source = source;
    } catch {
      currentHover.failed = true;
    }
    if (hover === currentHover) paint();
  }

  gallery.addEventListener("pointermove", event => {
    const thumb = event.target.closest("img[data-zoom-src]");
    if (event.pointerType !== "mouse" || event.buttons || !thumb?.naturalWidth) {
      hide();
      return;
    }

    const { clientX: x, clientY: y } = event;
    if (hover?.thumb === thumb) {
      hover.x = x;
      hover.y = y;
    } else {
      clearTimeout(timer);
      const currentHover = { thumb, x, y };
      hover = currentHover;
      timer = setTimeout(() => loadSource(currentHover), 220);
    }
    paint();
  });

  gallery.addEventListener("pointerout", event => {
    if (event.target === hover?.thumb) hide();
  });
  gallery.addEventListener("pointerdown", hide);
  window.addEventListener("scroll", hide, { capture: true, passive: true });
  window.addEventListener("resize", hide);
  window.addEventListener("blur", hide);
  return hide;
}
