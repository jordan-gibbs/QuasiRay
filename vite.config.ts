import { defineConfig, type Plugin } from 'vite';
import { resolve } from 'node:path';

/**
 * Strips WGSL line comments and redundant whitespace from `?raw` `.wgsl` imports in production builds.
 * Keeps source shaders 100% documented during dev while shrinking and cleaning production bundles.
 */
function minifyWgslRawPlugin(): Plugin {
  return {
    name: 'minify-wgsl-raw',
    apply: 'build',
    enforce: 'post',
    transform(code, id) {
      if (!id.endsWith('.wgsl?raw')) return null;
      const m = code.match(/^\s*export\s+default\s+("(?:[^"\\]|\\.)*")\s*;?\s*$/s);
      if (!m) return null;
      try {
        const rawSrc: string = JSON.parse(m[1]);
        const cleaned = rawSrc
          .replace(/\/\/[^\n\r]*/g, '')
          .replace(/[ \t]+/g, ' ')
          .replace(/\r?\n\s*\r?\n/g, '\n')
          .trim();
        return { code: `export default ${JSON.stringify(cleaned)};`, map: null };
      } catch {
        return null;
      }
    },
  };
}

export default defineConfig({
  plugins: [minifyWgslRawPlugin()],
  build: {
    target: 'es2022',
    sourcemap: false,
    chunkSizeWarningLimit: 900,
    rollupOptions: {
      input: {
        main: resolve(import.meta.dirname, 'index.html'),
        showcase: resolve(import.meta.dirname, 'showcase.html'),
        sdk: resolve(import.meta.dirname, 'examples/basic/index.html'),
        court: resolve(import.meta.dirname, 'examples/relighting/court.html'),
        studio: resolve(import.meta.dirname, 'examples/relighting/studio.html'),
      },
      output: {
        manualChunks(id) {
          if (id.includes('three-gpu-pathtracer') || id.includes('three-mesh-bvh')) {
            return 'pathtracer-ref';
          }
          if (id.includes('SSGINode') || id.includes('VXGINode')) {
            return 'three-rivals';
          }
          if (id.includes('node_modules/three')) {
            return 'three-webgpu';
          }
          return undefined;
        },
      },
    },
  },
});
