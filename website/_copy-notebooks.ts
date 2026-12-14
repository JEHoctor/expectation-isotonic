// Copy the notebooks published on the site from ../notebooks, so each has one source. Quarto runs this before rendering.
const NOTEBOOKS = ["CalArena_EDA.ipynb", "pool_log_loss.ipynb"];

for (const name of NOTEBOOKS) {
  Deno.copyFileSync(`../notebooks/${name}`, `notebooks/${name}`);
}
