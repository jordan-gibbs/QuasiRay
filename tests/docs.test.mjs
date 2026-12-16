import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readdir, readFile, stat } from 'node:fs/promises';
import { dirname, join } from 'node:path';

test('relative documentation links and gallery images resolve', async () => {
  const pages = ['README.md', 'CONTRIBUTING.md', 'THIRD_PARTY.md',
    ...(await readdir('docs')).filter(name => name.endsWith('.md')).map(name => 'docs/' + name)];
  for (const page of pages) {
    const markdown = await readFile(page, 'utf8');
    for (const [, link] of markdown.matchAll(/\]\(([^ )]+)\)/g)) {
      if (/^(https?:|#)/.test(link)) continue;
      const file = join(dirname(page), decodeURIComponent(link.split('#')[0]));
      assert(await stat(file).catch(() => null), page + ' links to missing ' + file);
    }
  }
});
