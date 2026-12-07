const gallery = document.getElementById("gallery");
const overlay = document.getElementById("gallery-overlay");
const rangeButtons = [...document.querySelectorAll("[data-band]")];
const galleryStatus = document.getElementById("gallery-status");
const preview = document.getElementById("image-preview");
const previewImage = preview.querySelector("img");
const tileTemplate = document.getElementById("gallery-tile");
const hideLens = setupGalleryZoom(gallery);

function galleryTile(sample, layer) {
  const tile = tileTemplate.content.cloneNode(true);
  const image = tile.querySelector("img");
  const button = tile.querySelector("button");
  const heatmap = sample.overlays[layer];
  const imageLayer = heatmap ? layer : "mask";
  const layerLabel = heatmap ? overlay.selectedOptions[0].textContent + " heatmap" : "Annotated mask";
  const caption = `${sample.method}, ${Math.round(100 * sample.prominence)}% prominence`;
  const fullImage = sample.full[imageLayer];

  image.src = heatmap ?? sample.image;
  if (fullImage) image.dataset.zoomSrc = fullImage;
  tile.querySelector("figcaption").textContent = caption;
  button.setAttribute("aria-label", `Enlarge ${caption}, ${layerLabel}`);
  button.addEventListener("click", () => {
    hideLens();
    previewImage.src = fullImage ?? image.src;
    previewImage.alt = `${layerLabel} on the ${sample.method} output`;
    preview.querySelector("h2").textContent = caption;
    preview.querySelector("figcaption").textContent = heatmap
      ? `${layerLabel} (${sample.reference})`
      : layerLabel;
    preview.showModal();
  });
  return tile;
}

function renderGallery(samples, band) {
  hideLens();
  const layer = overlay.value;
  const examples = samples.filter(sample => Math.min(3, Math.floor(sample.prominence * 4)) === band);
  for (const group of gallery.querySelectorAll("[data-subset]")) {
    const tiles = examples
      .filter(sample => sample.subset === group.dataset.subset)
      .map(sample => galleryTile(sample, layer));
    group.querySelector(".gallery-grid").replaceChildren(...tiles);
  }

  for (const button of rangeButtons) {
    button.setAttribute("aria-pressed", String(Number(button.dataset.band) === band));
  }
  const available = examples.filter(sample => sample.overlays[layer]).length;
  galleryStatus.textContent = layer !== "mask" && available < examples.length
    ? `Showing the annotated mask for ${examples.length - available} examples without this heatmap.`
    : "";
}

async function loadGallery() {
  try {
    const response = await fetch("./gallery.json");
    if (!response.ok) throw new Error(`Gallery request failed: ${response.status}`);
    const samples = await response.json();
    let band = Number(rangeButtons.find(button => button.getAttribute("aria-pressed") === "true").dataset.band);
    renderGallery(samples, band);
    for (const button of rangeButtons) {
      button.addEventListener("click", () => {
        band = Number(button.dataset.band);
        renderGallery(samples, band);
      });
    }
    overlay.addEventListener("change", () => renderGallery(samples, band));
  } catch (error) {
    console.error(error);
    galleryStatus.textContent = "The gallery could not be loaded. Open the page through a local or hosted web server.";
  }
}

// Only dismiss if the press and click both land on the backdrop.
function isBackdrop(event) {
  if (event.target !== preview) return false;
  const { left, right, top, bottom } = preview.getBoundingClientRect();
  const { clientX, clientY } = event;
  return clientX < left || clientX > right || clientY < top || clientY > bottom;
}

let pressedBackdrop = false;
preview.addEventListener("pointerdown", event => {
  pressedBackdrop = isBackdrop(event);
});
preview.addEventListener("click", event => {
  if (pressedBackdrop && isBackdrop(event)) preview.close();
  pressedBackdrop = false;
});
preview.addEventListener("close", () => {
  pressedBackdrop = false;
  previewImage.removeAttribute("src");
});

const copyCitation = document.getElementById("copy-citation");
copyCitation.addEventListener("click", async () => {
  const citation = document.getElementById("citation-code");
  try {
    await navigator.clipboard.writeText(citation.textContent.trim());
    copyCitation.dataset.state = "copied";
  } catch {
    const selection = window.getSelection();
    const range = document.createRange();
    range.selectNodeContents(citation);
    selection.removeAllRanges();
    selection.addRange(range);
    copyCitation.dataset.state = "selected";
  }
});

loadGallery();
