const assets = new URL('../assets/assistant-ai/', import.meta.url);
const examples = {
  greeting: ['Hello, nice to meet you', 'How is your day going?', 'How are you doing today?', 'Hi, how are things?'],
  phone: ['What number can I call to reach your company?', 'Give me your contact mobile number', 'I want to call your sales team', 'How do I reach you by telephone?', 'Give me a number to speak to someone'],
  whatsapp: ['What is your WhatsApp number?', 'Can I message your sales team on WhatsApp?', 'Give me a WhatsApp chat link'],
  contact: ['How do I get in touch with your company?', 'What is your email address?', 'How can I contact your support team?'],
  locations: ['Where is your showroom?', 'Where are your branches and experience centres?', 'What is your office address?'],
  catalogue: ['Send me the PDF product catalogue', 'Where can I download the full product catalogue?'],
  quote: ['How do I request a quote?', 'Can I get a quotation for a bulk order?', 'How do I check current prices and product availability?'],
};
const intents = Object.entries(examples).flatMap(([intent, phrases]) =>
  phrases.map(phrase => ({ intent, phrase })));

async function initialize() {
  const { env, pipeline } = await import(new URL('runtime/transformers.min.js', assets));
  env.allowRemoteModels = false;
  env.allowLocalModels = true;
  env.localModelPath = new URL('models/', assets).href;
  env.backends.onnx.wasm.wasmPaths = new URL('runtime/', assets).href;
  env.backends.onnx.wasm.numThreads = 1;

  const [extract, stored] = await Promise.all([
    pipeline('feature-extraction', 'minilm', { dtype: 'q8', device: 'wasm' }),
    fetch(new URL('product-embeddings.json', assets)).then(response => {
      if (!response.ok) throw new Error('Product embeddings unavailable');
      return response.json();
    }),
  ]);
  const vectors = (await extract(intents.map(item => item.phrase), { pooling: 'mean', normalize: true })).tolist();
  const products = stored.map(([id, encoded]) => ({
    id,
    vector: Int8Array.from(atob(encoded), char => char.charCodeAt(0)),
  }));
  return { extract, vectors, products };
}

let model;
self.onmessage = async ({ data: { id, question } }) => {
  try {
    const { extract, vectors, products } = await (model ??= initialize());
    if (!question) {
      self.postMessage({ id, ready: true });
      return;
    }
    const [query] = (await extract([question], { pooling: 'mean', normalize: true })).tolist();
    const similarity = (vector, scale = 1) =>
      query.reduce((score, value, index) => score + value * vector[index], 0) / scale;
    const bestIntent = vectors.reduce((best, vector, index) => {
      const score = similarity(vector);
      return score > best.score ? { intent: intents[index].intent, score } : best;
    }, { intent: null, score: 0 });
    const matches = products.map(({ id, vector }) => ({ id, score: similarity(vector, 127) }))
      .filter(item => item.score >= 0.40)
      .sort((a, b) => b.score - a.score)
      .slice(0, 4);
    const intent = bestIntent.score >= Math.max(0.44, (matches[0]?.score || 0) + 0.04) ? bestIntent.intent : null;
    self.postMessage({ id, intent, products: matches.map(item => item.id) });
  } catch (error) {
    console.warn('On-device AI:', error.message);
    self.postMessage({ id, error: true });
  }
};
