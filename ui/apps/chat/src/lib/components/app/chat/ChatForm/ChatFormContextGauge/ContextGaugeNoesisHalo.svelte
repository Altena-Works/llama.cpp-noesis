<!--
	Noesis-Halo O(1) memory utilization breakdown: GPU working desk (sink, recent window, recall)
	and Host pre-allocated pyramid tiers (Tier-R/M/L/XL/D, episodes, bounded dictionary, routing).
	Rendered only when a Noesis-Halo model is active.
-->
<script lang="ts">
	import type { NoesisHaloConfig, NoesisHaloMemoryStats } from '#lib/types/index.ts';
	import { formatFileSize, formatParameters } from '#lib/utils/formatters.ts';

	interface Props {
		config: NoesisHaloConfig | null;
		stats: NoesisHaloMemoryStats | null;
	}

	let { config, stats }: Props = $props();

	const caps = $derived(stats ?? config);

	const REGIME_LABELS: Record<string, string> = {
		abstained: 'Abstained',
		csr: 'CSR',
		flat_hybrid: 'Flat-Hybrid',
		peaked: 'Peaked'
	};

	const regimeLabel = $derived.by(() => {
		if (!stats) return null;

		if (stats.last_abstained) return 'Abstained';

		return REGIME_LABELS[stats.last_regime] ?? stats.last_regime;
	});

	function fillPercent(used: number, cap: number): number {
		if (cap <= 0 || used <= 0) return 0;

		return Math.min(100, (used / cap) * 100);
	}

	function formatCompactBytes(bytes: number): string {
		return formatFileSize(bytes).replace(' Bytes', ' B');
	}
</script>

{#snippet meterRow(
	label: string,
	tag: string | null,
	used: number,
	cap: number,
	unit: string,
	colorClass: string,
	subtitle?: string
)}
	<li class="flex flex-col gap-1">
		<div class="flex items-center gap-2">
			<span aria-hidden="true" class={['size-2 shrink-0 rounded-[2px]', colorClass]}></span>

			<span class="min-w-0 flex-1 truncate text-muted-foreground">
				{label}{#if tag}<span class="ml-1 text-muted-foreground/70">{tag}</span>{/if}
			</span>

			<span class="font-mono text-foreground/90">
				{formatParameters(used)}
				<span class="text-muted-foreground">/ {formatParameters(cap)} {unit}</span>
			</span>
		</div>

		<div class="h-1 w-full overflow-hidden rounded-full bg-muted">
			<div
				style:width="{fillPercent(used, cap)}%"
				class={['h-full transition-[width] duration-300', colorClass]}
			></div>
		</div>

		{#if subtitle}
			<div class="pl-4 text-[11px] font-mono text-muted-foreground/80">
				{subtitle}
			</div>
		{/if}
	</li>
{/snippet}

{#if caps}
	<div
		class="mt-1 flex flex-col gap-3 border-t border-divider pt-3 text-caption max-md:text-body-sm"
		data-testid="noesis-halo-memory"
	>
		<!-- GPU Tier-0 Working Desk -->
		<div class="flex flex-col gap-1.5">
			<div class="flex items-center justify-between">
				<h3 class="text-label-sm uppercase tracking-wide text-muted-foreground/70 max-md:text-caption">
					GPU desk
				</h3>

				{#if stats && stats.gpu_kv_est_bytes > 0}
					<span class="font-mono text-[11px] text-muted-foreground">
						~{formatCompactBytes(stats.gpu_kv_est_bytes)}
					</span>
				{/if}
			</div>

			<ul class="flex flex-col gap-2">
				{@render meterRow(
					'Recent window',
					null,
					stats?.window_cnt ?? 0,
					caps.window_cap,
					'tok',
					'bg-(--blue-550)'
				)}
				{@render meterRow(
					'Recall slots',
					null,
					stats?.recall_cnt ?? 0,
					caps.recall_cap,
					'tok',
					'bg-(--fill-info)'
				)}
				{@render meterRow(
					'Attention sink',
					null,
					stats?.sink_cnt ?? 0,
					caps.sink_cap,
					'tok',
					'bg-muted-foreground/60'
				)}
			</ul>
		</div>

		<!-- Host Tier-1/2 Pyramid Memory -->
		<div class="flex flex-col gap-1.5">
			<div class="flex items-center justify-between">
				<h3 class="text-label-sm uppercase tracking-wide text-muted-foreground/70 max-md:text-caption">
					Host pyramid (O(1))
				</h3>

				{#if stats && stats.host_bytes > 0}
					<span class="font-mono text-[11px] text-muted-foreground">
						{formatCompactBytes(stats.host_bytes)}
					</span>
				{/if}
			</div>

			<ul class="flex flex-col gap-2">
				{@render meterRow(
					'Tier-R',
					'1×',
					stats?.r_cnt ?? 0,
					caps.r_cap,
					'blk',
					'bg-(--green-550)'
				)}
				{@render meterRow(
					'Tier-M',
					'4×',
					stats?.m_cnt ?? 0,
					caps.m_cap,
					'blk',
					'bg-(--amber-400)'
				)}
				{@render meterRow(
					'Tier-L',
					'16×',
					stats?.l_cnt ?? 0,
					caps.l_cap,
					'blk',
					'bg-(--amber-650)'
				)}
				{#if caps.xl_cap > 0}
					{@render meterRow(
						'Tier-XL',
						'64×',
						stats?.xl_cnt ?? 0,
						caps.xl_cap,
						'blk',
						'bg-muted-foreground/70'
					)}
				{/if}
				{@render meterRow(
					'Tier-D',
					'Pin',
					stats?.d_cnt ?? 0,
					caps.d_cap,
					'blk',
					'bg-(--blue-550)/75',
					stats && stats.d_cnt > 0
						? `P0: ${stats.d_p0_cnt} · P1: ${stats.d_p1_cnt}`
						: undefined
				)}
			</ul>
		</div>

		<!-- Index & Routing Telemetry -->
		<div class="flex flex-col gap-1.5 border-t border-divider pt-2.5">
			<div class="flex justify-between gap-2">
				<span class="text-muted-foreground">
					Episodes{#if stats?.gist_encoder_attached}
						<span class="ml-1 text-muted-foreground/70">Gist {stats.gist_d_vec}d</span>
					{/if}
				</span>
				<span class="font-mono text-muted-foreground">
					{formatParameters(stats?.ep_cnt ?? 0)} / {formatParameters(caps.ep_cap)}
				</span>
			</div>

			<div class="flex justify-between gap-2">
				<span class="text-muted-foreground">Identifier dict</span>
				<span class="font-mono text-muted-foreground">
					{formatParameters(stats?.dict_keys_cnt ?? 0)} / {formatParameters(caps.dict_keys_cap)}
				</span>
			</div>

			{#if stats}
				<div class="flex justify-between gap-2">
					<span class="text-muted-foreground">Evicted archived</span>
					<span class="font-mono text-muted-foreground">
						{formatParameters(stats.committed_evicted_tokens)} tok
						{#if stats.sealed_pages_total > 0}
							({formatParameters(stats.sealed_pages_total)}p)
						{/if}
					</span>
				</div>

				{#if stats.turn_idx > 0 && regimeLabel}
					<div class="flex justify-between gap-2">
						<span class="text-muted-foreground">Last route</span>
						<span class="font-mono text-muted-foreground">
							{regimeLabel} · {stats.last_route_ms.toFixed(1)} ms
						</span>
					</div>
				{/if}

				{#if stats.pos_epoch_offset > 0}
					<div class="flex justify-between gap-2">
						<span class="text-muted-foreground">Epoch offset</span>
						<span class="font-mono text-muted-foreground">
							+{formatParameters(stats.pos_epoch_offset)}
						</span>
					</div>
				{/if}
			{/if}
		</div>
	</div>
{/if}
