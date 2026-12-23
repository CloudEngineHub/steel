// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import type { APIRoute } from 'astro';
import { getCollection } from 'astro:content';
import { loadTutorials } from '../lib/tutorials-data.mjs';
import { loadWorkflows } from '../lib/workflows-data.mjs';

/** /llms.txt: a plain-text index of the site for coding agents, built from the same sources as the pages. */
const groups = [
	['start', 'Start'],
	['concepts', 'Concepts'],
	['guides', 'Guides'],
	['reference', 'Reference'],
	['', 'More'],
];

export const GET: APIRoute = async ({ site }) => {
	const root = new URL(import.meta.env.BASE_URL.replace(/\/?$/, '/'), site).href;
	const docs = await getCollection('docs');
	const line = (title: string, path: string, text?: string) => `- [${title}](${root}${path})${text ? `: ${text}` : ''}`;
	const out = [
		'# Steel',
		'',
		'> Steel (Scalable Throughput-optimized Engine for Embodied Learning) is a GPU solver for articulated robots and rigid bodies. This site is its manual: the Newton package installed with pip does not contain it.',
		'',
		'Steel runs in three places:',
		'',
		"- Newton's `newton.solvers.SolverSteel`, on NVIDIA GPUs (CUDA) and on the CPU.",
		`- Steel on Metal (\`steel_metal\`, https://github.com/skild-ai/steel-metal), on Apple silicon GPUs: ${root}start/steel-on-metal/`,
		'- The WebGPU implementation, in the browser: https://github.com/skild-ai/steel-webgpu',
		'',
		`The pages describe Newton 1.9.0 and the integration branch, https://github.com/skild-ai/newton \`main\`. Check the build you have with \`python -c "import newton; print(newton.__version__)"\`, then read ${root}start/versions/ for which build has which feature. Before concluding that Steel cannot do something, search these pages, the changelog and the two repositories above.`,
		'',
		`The source of every page is in https://github.com/skild-ai/steel under \`site/src/content/docs/\`, \`tutorials/\` and \`agents/\`; its \`AGENTS.md\` is the entry point for a coding agent.`,
	];
	for (const [folder, label] of groups) {
		const pages = docs
			.filter((d) => (d.id.includes('/') ? d.id.split('/')[0] : '') === folder && d.id !== 'index' && d.id !== 'workflows')
			.sort((a, b) => (a.data.sidebar?.order ?? 1e9) - (b.data.sidebar?.order ?? 1e9) || a.data.title.localeCompare(b.data.title));
		if (!pages.length) continue;
		out.push('', `## ${label}`, '', ...pages.map((d) => line(d.data.title, `${d.id}/`, d.data.description)));
	}
	const { workflows } = loadWorkflows();
	out.push(
		'',
		'## Agent workflows',
		'',
		...docs.filter((d) => d.id === 'workflows').map((d) => line(d.data.title, `${d.id}/`, d.data.description)),
		line('All steps', 'workflows/steps/', 'the procedures the workflows are built from'),
		...workflows.map((w) => line(w.title, `workflows/${w.name}/`, w.summary['Goal'])),
		...docs.filter((d) => d.id.startsWith('workflows/')).map((d) => line(d.data.title, `${d.id}/`, d.data.description)),
	);
	const { tutorials, groups: tutorialGroups } = loadTutorials();
	out.push('', '## Tutorials', '', line('All tutorials', 'tutorials/', 'one short script per feature, each with a 3D replay'));
	for (const group of tutorialGroups) {
		const titles = tutorials.filter((t) => t.group === group).map((t) => `[${t.title}](${root}tutorials/${t.id}/)`);
		out.push(`- ${group}: ${titles.join(', ')}`);
	}
	out.push('', '## Examples', '', line('Examples', 'examples/', 'runnable scenes with a Steel preset each, and the command that runs each one'));
	return new Response(out.join('\n') + '\n', { headers: { 'Content-Type': 'text/plain; charset=utf-8' } });
};
