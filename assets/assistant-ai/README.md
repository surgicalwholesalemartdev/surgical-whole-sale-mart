# On-device Product Assistant

GitHub Pages serves the model and runtime as static assets. The assistant starts the module worker only after the visitor enables AI. Inference runs locally using WebAssembly and needs no API key or external service. The model ranks product listings and recognizes company-related requests. The storefront formats replies using catalog and company data.

## Third-party components

- The model files are from [Xenova/all-MiniLM-L6-v2](https://huggingface.co/Xenova/all-MiniLM-L6-v2/tree/751bff37182d3f1213fa05d7196b954e230abad9), revision `751bff37182d3f1213fa05d7196b954e230abad9`, under the Apache 2.0 license included in `runtime/LICENSE-Apache-2.0.txt`.
- The runtime files are from [Transformers.js 3.8.1](https://www.npmjs.com/package/@huggingface/transformers/v/3.8.1), under Apache 2.0. They include ONNX Runtime Web, © Microsoft Corporation, under the MIT license in `runtime/LICENSE-ONNXRuntime.txt`. [ONNX Runtime third-party notices](https://github.com/microsoft/onnxruntime/blob/main/ThirdPartyNotices.txt)

Refresh `product-embeddings.json` when catalog names or descriptions change. With `@huggingface/transformers@3.8.1` installed, run `node scripts/build-assistant-index.mjs` from the repository root.
