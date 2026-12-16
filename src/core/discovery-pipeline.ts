import { enrichModelDraft } from './model-enrichment'
import { matchesModelFilter, type ModelFilter } from './model-filter'
import { disambiguateModelNames, resolveModelDisplayName, resolveModelOwner } from './model-naming'
import { normalizeDiscoveredRawModel, type DiscoveredModelDraft, type DiscoveredRawModel } from './model-types'
import type { ModelEnricher, ModelEnrichmentContext } from './model-enrichment'

export type ModelClassification = 'chat' | 'embedding' | 'unknown'

export interface DiscoveryPipelineOptions {
  readonly filter: ModelFilter
  readonly smartModelName: boolean
  readonly enricher?: ModelEnricher
  readonly enrichmentContext?: ModelEnrichmentContext
  readonly classify?: (model: DiscoveredRawModel) => ModelClassification
}

export function classifyDiscoveredModel(model: DiscoveredRawModel): ModelClassification {
  const lowerId = model.id.toLowerCase()
  return lowerId.includes('embedding') || lowerId.includes('embed') ? 'embedding' : 'chat'
}

const REASONING_EFFORTS = new Set(['none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max', 'ultra'])

function capabilityFlags(model: DiscoveredRawModel): Record<string, unknown> | undefined {
  const value = model.capabilities
  return value && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown>
    : undefined
}

/** Read explicitly advertised input modalities, never infer them from output
 * generation flags or a model name. Non-chat models may have different
 * meanings for these flags (e.g. image editing), so leave them to enrichers. */
function inlineInputModalities(model: DiscoveredRawModel): string[] | undefined {
  const caps = capabilityFlags(model)
  if (!caps || caps.chat === false) return undefined
  const media = ['image', 'video', 'audio'].filter(kind => caps[kind] === true)
  return media.length > 0 ? ['text', ...media] : undefined
}

function inlineReasoningVariants(model: DiscoveredRawModel): Record<string, { reasoningEffort: string }> | undefined {
  const efforts = capabilityFlags(model)?.reasoning_efforts
  if (!Array.isArray(efforts)) return undefined
  const names = [...new Set(efforts
    .filter((effort): effort is string => typeof effort === 'string')
    .map(effort => effort.trim().toLowerCase())
    .filter(effort => REASONING_EFFORTS.has(effort)))]
  // An explicitly empty list means no named effort is advertised; null or a
  // malformed list must not disable the existing generic fallback.
  if (efforts.length > 0 && names.length === 0) return undefined
  return Object.fromEntries(names.map(reasoningEffort => [reasoningEffort, { reasoningEffort }]))
}

function createInitialDraft(model: DiscoveredRawModel, classification: ModelClassification): DiscoveredModelDraft {
  const owner = resolveModelOwner({ id: model.id, raw: model })
  return {
    id: model.id,
    name: model.id,
    raw: model,
    ...(owner ? { organizationOwner: owner } : {}),
    ...(classification === 'chat' ? { modalities: { input: inlineInputModalities(model) ?? ['text'], output: ['text'] } } : {}),
  }
}

/**
 * Host-independent model processing. Fetching, credentials, persistence and
 * final V1/V2 mapping stay outside this function.
 */
export function discoverModelDrafts(
  values: readonly unknown[],
  options: DiscoveryPipelineOptions,
): DiscoveredModelDraft[] {
  const drafts: DiscoveredModelDraft[] = []
  const classify = options.classify ?? classifyDiscoveredModel

  for (const value of values) {
    const model = normalizeDiscoveredRawModel(value)
    if (!model || !matchesModelFilter(model, options.filter)) continue

    const classification = classify(model)
    if (classification === 'embedding') continue

    const enriched = enrichModelDraft(createInitialDraft(model, classification), options.enricher, options.enrichmentContext)
    if (enriched.skipped) continue

    // Use inline flags only as defaults: an explicit provider enricher
    // remains authoritative, including false flags and empty variant lists.
    const draft = enriched.draft
    const caps = capabilityFlags(model)
    if (classification === 'chat' && caps) {
      if (draft.toolCall === undefined && typeof draft.capabilities?.tools !== 'boolean'
          && typeof caps.tools === 'boolean') draft.toolCall = caps.tools
      if (draft.reasoning === undefined && typeof caps.reasoning === 'boolean') {
        draft.reasoning = caps.reasoning
      }
      const inlineInput = inlineInputModalities(model)
      if (inlineInput && !draft.modalities?.input) {
        draft.modalities = { ...draft.modalities, input: inlineInput }
      }
      if (inlineInput && draft.attachment === undefined
          && draft.modalities?.input?.some(kind => kind !== 'text' && inlineInput.includes(kind))) {
        draft.attachment = true
      }
      if (draft.reasoning === true && draft.variants === undefined) {
        const variants = inlineReasoningVariants(model)
        if (variants !== undefined) draft.variants = variants
      }
    }

    drafts.push({
      ...enriched.draft,
      name: resolveModelDisplayName(model, options.smartModelName, enriched.metadataName),
    })
  }

  if (options.smartModelName) disambiguateModelNames(drafts)
  return drafts
}
