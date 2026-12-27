// Guards how the context panel opens - a phone shows it in a drawer, while a wider screen opens a
// popover from the gauge on click (not on hover) and closes it on Escape or a click outside - and
// what its summary line says: the window spent, the speed averaged, and a colour on those numbers
// only once the window is running short.

import {
	conversation,
	conversationMessages,
	MODEL_NAME,
	modelServerProps,
	seedStores,
	ServerRole
} from '../stories/chat/form/fixtures';
import ChatFormContextGauge from '#lib/components/app/chat/ChatForm/ChatFormContextGauge/ChatFormContextGauge.svelte';
import ContextGaugeDrawer from '#lib/components/app/chat/ChatForm/ChatFormContextGauge/ContextGaugeDrawer.svelte';
import ContextGaugePanel from '#lib/components/app/chat/ChatForm/ChatFormContextGauge/ContextGaugePanel.svelte';
import { gaugePopup } from '#lib/components/app/chat/ChatForm/ChatFormContextGauge/gauge-popup.svelte.ts';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { page, userEvent } from 'vitest/browser';
import { render } from 'vitest-browser-svelte';

const PHONE = { height: 844, width: 390 };
const DESKTOP = { height: 900, width: 1280 };

describe('context panel', () => {
	beforeEach(async () => {
		gaugePopup.open = false;
	});

	afterEach(async () => {
		gaugePopup.open = false;
		await page.viewport(DESKTOP.width, DESKTOP.height);
	});

	it('shows the panel in a drawer on a phone', async () => {
		await page.viewport(PHONE.width, PHONE.height);

		const screen = render(ContextGaugeDrawer);

		gaugePopup.open = true;

		await expect.element(screen.getByRole('heading', { name: 'Context' })).toBeVisible();
	});

	it('opens the popover on click, not on hover, on a wider screen', async () => {
		await page.viewport(DESKTOP.width, DESKTOP.height);

		render(ChatFormContextGauge);

		const trigger = page.getByRole('button', { name: 'Context usage' });

		await trigger.hover();
		expect(gaugePopup.open).toBe(false);

		await trigger.click();
		await expect.element(page.getByRole('dialog')).toBeVisible();

		await userEvent.keyboard('{Escape}');
		await expect.poll(() => gaugePopup.open).toBe(false);
	});

	it('closes the popover on a click outside', async () => {
		await page.viewport(DESKTOP.width, DESKTOP.height);

		render(ChatFormContextGauge);

		await page.getByRole('button', { name: 'Context usage' }).click();
		await expect.element(page.getByRole('dialog')).toBeVisible();

		await userEvent.click(document.body, { position: { x: 5, y: 5 } });
		await expect.poll(() => gaugePopup.open).toBe(false);
	});
});

const N_CTX = 32768;

/** The two numbers of the summary row, as the classes they are painted with. */
function valueClasses(container: HTMLElement): string[] {
	// the innermost div naming both halves, so the panel around it is not mistaken for the row
	const row = [...container.querySelectorAll('div')]
		.filter((d) => d.textContent?.includes('used') && d.textContent?.includes('remaining'))
		.at(-1);

	if (!row) throw new Error('the gauge summary row is missing');

	return [...row.querySelectorAll(':scope > span > span')].map((span) => span.className);
}

describe('context gauge summary', () => {
	let restore: (() => void) | null = null;

	const seed = (promptTokens: number) => {
		restore = seedStores({
			activeConversation: conversation,
			activeMessages: conversationMessages(promptTokens),
			modelProps: {
				[MODEL_NAME]: modelServerProps({
					default_generation_settings: { n_ctx: N_CTX }
				} as Partial<ApiLlamaCppServerProps>)
			},
			serverProps: modelServerProps(),
			serverRole: ServerRole.MODEL
		});
	};

	afterEach(() => {
		restore?.();
		restore = null;
	});

	it('sums up the run’s speed among the details, not in the window line', async () => {
		seed(6000);

		const screen = render(ContextGaugePanel);

		await expect
			.poll(() => /\d+\.\d\s+tk\/s/.test((screen.container.textContent ?? '').replace(/\s+/g, ' ')))
			.toBe(true);

		// the window's own line stays a window: the label and used over available, nothing else
		const windowLine = [...screen.container.querySelectorAll('div')]
			.filter((d) => (d.textContent ?? '').startsWith('Context'))
			.at(-1);

		expect(windowLine?.textContent).not.toContain('tk/s');
	});

	it('paints its numbers in the panel’s ink while the window has room', async () => {
		seed(6000);

		const screen = render(ContextGaugePanel);

		await expect.poll(() => valueClasses(screen.container).length).toBe(2);
		expect(valueClasses(screen.container)).toEqual(['text-foreground', 'text-foreground']);
	});

	it('colours both numbers as the window runs short', async () => {
		seed(27500);

		const screen = render(ContextGaugePanel);

		await expect
			.poll(() => valueClasses(screen.container).every((c) => c.includes('text-fg-warning')))
			.toBe(true);
	});

	it('colours both numbers red past the critical threshold', async () => {
		seed(31500);

		const screen = render(ContextGaugePanel);

		await expect
			.poll(() => valueClasses(screen.container).every((c) => c.includes('text-fg-danger')))
			.toBe(true);
	});

	it('shows inf and keeps the dial ring static without a growing arc under Noesis-Halo', async () => {
		restore = seedStores({
			activeConversation: conversation,
			activeMessages: conversationMessages(31500),
			modelProps: {
				[MODEL_NAME]: modelServerProps({
					default_generation_settings: { n_ctx: N_CTX },
					noesis_halo: true
				} as Partial<ApiLlamaCppServerProps>)
			},
			serverProps: modelServerProps({ noesis_halo: true } as Partial<ApiLlamaCppServerProps>),
			serverRole: ServerRole.MODEL
		});

		const panel = render(ContextGaugePanel);

		await expect.poll(() => (panel.container.textContent ?? '').includes('/ inf')).toBe(true);
		expect(panel.container.textContent).toContain('inf');
		expect(valueClasses(panel.container)).toEqual(['text-foreground', 'text-foreground']);

		const dial = render(ChatFormContextGauge);

		await expect.poll(() => dial.container.querySelectorAll('svg circle').length).toBe(1);
	});

	it('keeps finite context and the animated progress arc for non-Noesis-Halo models', async () => {
		restore = seedStores({
			activeConversation: conversation,
			activeMessages: conversationMessages(6000),
			modelProps: {
				[MODEL_NAME]: modelServerProps({
					default_generation_settings: { n_ctx: N_CTX },
					noesis_halo: false
				} as Partial<ApiLlamaCppServerProps>)
			},
			serverProps: modelServerProps({ noesis_halo: false } as Partial<ApiLlamaCppServerProps>),
			serverRole: ServerRole.MODEL
		});

		const panel = render(ContextGaugePanel);

		await expect.poll(() => (panel.container.textContent ?? '').includes('/ 32.77K')).toBe(true);
		expect(panel.container.textContent).not.toContain('/ inf');

		const dial = render(ChatFormContextGauge);

		await expect.poll(() => dial.container.querySelectorAll('svg circle').length).toBe(2);
		expect(panel.container.querySelector('[data-testid="noesis-halo-memory"]')).toBeNull();
	});

	it('grays out and disables compaction and shows per-tier memory usage only under Noesis-Halo', async () => {
		const haloStats = {
			committed_evicted_tokens: 18432,
			d_cap: 256,
			d_cnt: 14,
			d_p0_cnt: 5,
			d_p1_cnt: 9,
			dict_keys_cap: 16384,
			dict_keys_cnt: 412,
			ep_cap: 256,
			ep_cnt: 9,
			gist_d_vec: 128,
			gist_encoder_attached: true,
			gpu_kv_est_bytes: 134217728,
			host_bytes: 268435456,
			l_cap: 1024,
			l_cnt: 32,
			last_abstained: false,
			last_regime: 'peaked' as const,
			last_route_ms: 1.4,
			last_used_continuity: true,
			m_cap: 512,
			m_cnt: 96,
			page_size: 16,
			pos_epoch_offset: 0,
			r_cap: 256,
			r_cnt: 180,
			recall_cap: 512,
			recall_cnt: 128,
			sealed_pages_total: 1152,
			sink_cap: 4,
			sink_cnt: 4,
			turn_idx: 7,
			window_cap: 1024,
			window_cnt: 1020,
			xl_cap: 512,
			xl_cnt: 3
		};

		const msgs = conversationMessages(31500);
		const lastMsg = msgs[msgs.length - 1];

		if (lastMsg.timings) {
			lastMsg.timings = { ...lastMsg.timings, noesis_halo: haloStats };
		}

		restore = seedStores({
			activeConversation: conversation,
			activeMessages: msgs,
			modelProps: {
				[MODEL_NAME]: modelServerProps({
					default_generation_settings: { n_ctx: N_CTX },
					noesis_halo: true,
					noesis_halo_config: {
						d_cap: 256,
						dict_keys_cap: 16384,
						ep_cap: 256,
						l_cap: 1024,
						m_cap: 512,
						page_size: 16,
						r_cap: 256,
						recall_cap: 512,
						sink_cap: 4,
						window_cap: 1024,
						xl_cap: 512
					}
				} as Partial<ApiLlamaCppServerProps>)
			},
			serverProps: modelServerProps({ noesis_halo: true } as Partial<ApiLlamaCppServerProps>),
			serverRole: ServerRole.MODEL
		});

		const panel = render(ContextGaugePanel);

		await expect
			.poll(() => panel.container.querySelector('[data-testid="noesis-halo-memory"]') !== null)
			.toBe(true);

		const memText = panel.container.querySelector('[data-testid="noesis-halo-memory"]')?.textContent ?? '';

		expect(memText).toContain('GPU desk');
		expect(memText).toContain('Recent window');
		expect(memText).toContain('Recall slots');
		expect(memText).toContain('Attention sink');
		expect(memText).toContain('Host pyramid (O(1))');
		expect(memText).toContain('Tier-R');
		expect(memText).toContain('Tier-M');
		expect(memText).toContain('Tier-L');
		expect(memText).toContain('Tier-XL');
		expect(memText).toContain('Tier-D');
		expect(memText).toContain('P0: 5 · P1: 9');
		expect(memText).toContain('Episodes');
		expect(memText).toContain('Gist 128d');
		expect(memText).toContain('Identifier dict');
		expect(memText).toContain('Evicted archived');
		expect(memText).toContain('Peaked · 1.4 ms');

		const compactBtn = panel.getByRole('button', { name: 'Compact conversation' });

		await expect.element(compactBtn).toBeDisabled();
		expect((compactBtn.element() as HTMLButtonElement).className).toContain('bg-muted');
	});

	it('keeps compaction enabled and hides Noesis-Halo memory panel for non-Noesis-Halo models', async () => {
		restore = seedStores({
			activeConversation: conversation,
			activeMessages: conversationMessages(6000),
			config: { compactionPreservedSteps: 1 },
			modelProps: {
				[MODEL_NAME]: modelServerProps({
					default_generation_settings: { n_ctx: N_CTX },
					noesis_halo: false
				} as Partial<ApiLlamaCppServerProps>)
			},
			serverProps: modelServerProps({ noesis_halo: false } as Partial<ApiLlamaCppServerProps>),
			serverRole: ServerRole.MODEL
		});

		const panel = render(ContextGaugePanel);

		const compactBtn = panel.getByRole('button', { name: 'Compact conversation' });

		await expect.element(compactBtn).toBeEnabled();
		expect(panel.container.querySelector('[data-testid="noesis-halo-memory"]')).toBeNull();
	});
});
