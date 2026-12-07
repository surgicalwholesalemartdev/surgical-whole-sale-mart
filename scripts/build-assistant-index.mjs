// Run with @huggingface/transformers@3.8.1 installed, or pass its Node module path.
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const modulePath = process.argv[2];
const { env, pipeline } = await import(modulePath
  ? pathToFileURL(resolve(modulePath)).href
  : '@huggingface/transformers');
const assets = new URL('../assets/assistant-ai/', import.meta.url);
env.allowRemoteModels = false;
env.localModelPath = fileURLToPath(new URL('models/', assets));

const extract = await pipeline('feature-extraction', 'minilm', { dtype: 'q8' });
try {
  const { products } = JSON.parse(await readFile(new URL('../data/catalog.json', import.meta.url), 'utf8'));
  const rows = [];
  for (let start = 0; start < products.length; start += 16) {
    const batch = products.slice(start, start + 16);
    const texts = batch.map(product => [product.name, product.sourceName, product.subcategory, product.description]
      .filter(Boolean).join('. ')
      .replace(/\bI\.?C\.?U\b/gi, 'ICU intensive care for critically ill patients')
      .slice(0, 300));
    const embeddings = (await extract(texts, { pooling: 'mean', normalize: true })).tolist();
    batch.forEach((product, index) => {
      const bytes = Int8Array.from(embeddings[index], value => Math.round(value * 127));
      rows.push([product.id, Buffer.from(bytes.buffer).toString('base64')]);
    });
  }
  await writeFile(new URL('product-embeddings.json', assets), JSON.stringify(rows) + '\n');
} finally {
  await extract.dispose();
}
