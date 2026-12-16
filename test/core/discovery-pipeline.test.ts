import { describe, expect, it } from 'vitest'
import { discoverModelDrafts } from '../../src/core/discovery-pipeline'
import { mapToDiscoveredV2Model, mapToV1Model } from '../../src/core/model-mapper'
import { createVLLMEnricher } from '../../src/utils/model-info/vllm'

describe('shared discovery pipeline', () => {
  it('normalizes, filters, classifies, enriches, names, and disambiguates', () => {
    const drafts = discoverModelDrafts([
      { id: 'openai/gpt-5', owned_by: 'openai', available: true },
      { id: 'github-copilot/gpt-5', owned_by: 'github-copilot', available: true },
      { id: 'text-embedding-3-large' },
      { id: 'ignored', available: false },
      { id: 'invalid', available: true },
      null,
    ], {
      filter: {
        includeBy: [{ field: 'available', equals: true }],
        excludeBy: [],
        includeRegex: [/gpt/],
        excludeRegex: [],
      },
      smartModelName: true,
    })

    expect(drafts.map((draft) => draft.id)).toEqual(['openai/gpt-5', 'github-copilot/gpt-5'])
    expect(drafts.map((draft) => draft.name)).toEqual(['GPT 5 (Openai)', 'GPT 5 (Github Copilot)'])
  })

  it('assigns organizationOwner preferring owned_by over ID namespace', () => {
    const drafts = discoverModelDrafts([
      { id: 'gateway/model-a', owned_by: 'anthropic' },
      { id: 'meta/llama-3' },
      { id: 'custom-model' },
    ], {
      filter: { includeBy: [], excludeBy: [], includeRegex: [], excludeRegex: [] },
      smartModelName: false,
    })

    expect(drafts.find((d) => d.id === 'gateway/model-a')?.organizationOwner).toBe('anthropic')
    expect(drafts.find((d) => d.id === 'meta/llama-3')?.organizationOwner).toBe('meta')
    expect(drafts.find((d) => d.id === 'custom-model')?.organizationOwner).toBeUndefined()
  })
})

describe('inline model-card capabilities', () => {
  const options = {
    filter: { includeBy: [], excludeBy: [], includeRegex: [], excludeRegex: [] },
    smartModelName: false,
  }
  const card = {
    id: 'qwen4-35b-a3b-swift',
    owned_by: 'radiance',
    max_model_len: 262_144,
    capabilities: {
      chat: true, tools: true, reasoning: true, image: true, video: true, audio: false,
      reasoning_efforts: ['none', 'minimal', 'low', 'high', 'xhigh'],
    },
  }

  it('uses explicit flags and named efforts even without an enricher', () => {
    const [draft] = discoverModelDrafts([card], options)
    expect(mapToV1Model(draft)).toMatchObject({
      reasoning: true, tool_call: true, attachment: true,
      modalities: { input: ['text', 'image', 'video'], output: ['text'] },
      variants: { xhigh: { reasoningEffort: 'xhigh' } },
    })
    const mapped = mapToDiscoveredV2Model(draft, options)
    expect(mapped.capabilities).toEqual({ tools: true, input: ['text', 'image', 'video'], output: ['text'] })
    expect(mapped.variants?.map(v => v.id)).toEqual(card.capabilities.reasoning_efforts)
  })

  it('combines inline capabilities with vLLM context enrichment', () => {
    const [draft] = discoverModelDrafts([card], { ...options, enricher: createVLLMEnricher(null) })
    const mapped = mapToDiscoveredV2Model(draft, options)
    expect(mapped.limit).toEqual({ context: 262_144, output: 32_000 })
    expect(mapped.capabilities.input).toEqual(['text', 'image', 'video'])
    expect(mapped.variants?.map(v => v.id)).toEqual(card.capabilities.reasoning_efforts)
  })

  it('preserves explicit false flags and never infers media output from input support', () => {
    const [draft] = discoverModelDrafts([{
      id: 'text-only',
      capabilities: {
        tools: false, reasoning: false, image: false, video: false, audio: false,
        image_generation: true, reasoning_efforts: ['high'],
      },
    }], options)
    expect(mapToV1Model(draft)).toMatchObject({ reasoning: false, tool_call: false })
    const mapped = mapToDiscoveredV2Model(draft, options)
    expect(mapped.capabilities).toEqual({ tools: false, input: ['text'], output: ['text'] })
    expect(mapped.reasoning).toBeUndefined()
    expect(mapped.variants).toBeUndefined()
  })

  it('lets explicit enrichers override flags, modalities and variants', () => {
    const [draft] = discoverModelDrafts([card], {
      ...options,
      enricher: { enrich: () => ({
        toolCall: false, reasoning: false, modalities: { input: ['text'], output: ['text'] },
        variants: [],
      }) },
    })
    const mapped = mapToDiscoveredV2Model(draft, options)
    expect(mapped.capabilities).toEqual({ tools: false, input: ['text'], output: ['text'] })
    expect(mapped.reasoning).toBeUndefined()
    expect(mapped.variants).toEqual([])
  })

  it('retains explicit enricher capability flags even when the raw flags disagree', () => {
    const [draft] = discoverModelDrafts([{
      ...card, capabilities: { ...card.capabilities, tools: false },
    }], {
      ...options,
      enricher: { enrich: () => ({ capabilities: { tools: true }, modalities: { output: ['text'] } }) },
    })
    expect(mapToDiscoveredV2Model(draft, options).capabilities).toEqual({
      tools: true, input: ['text', 'image', 'video'], output: ['text'],
    })
  })

  it('does not interpret non-chat image processing as chat attachment support', () => {
    const [draft] = discoverModelDrafts([{
      id: 'image-editor', capabilities: { chat: false, image: true, image_edit: true },
    }], options)
    expect(draft.modalities).toEqual({ input: ['text'], output: ['text'] })
    expect(draft.attachment).toBeUndefined()
  })

  it('does not enable attachments against an explicit enricher refusal', () => {
    const [draft] = discoverModelDrafts([card], {
      ...options, enricher: { enrich: () => ({ attachment: false }) },
    })
    expect(mapToDiscoveredV2Model(draft, options).attachment).toBe(false)
  })

  it('normalizes known efforts and ignores malformed or unknown entries', () => {
    const [draft] = discoverModelDrafts([{
      ...card, capabilities: { ...card.capabilities, reasoning_efforts: [' HIGH ', 'high', 'xhigh', null, 3, '__proto__', 'unknown'] },
    }], options)
    expect(mapToDiscoveredV2Model(draft, options).variants?.map(v => v.id)).toEqual(['high', 'xhigh'])
  })

  it.each([undefined, null, 'high', ['unrecognized']])('keeps the existing reasoning fallback for %j', (efforts) => {
    const [draft] = discoverModelDrafts([{
      ...card, capabilities: { ...card.capabilities, reasoning_efforts: efforts },
    }], options)
    expect(mapToDiscoveredV2Model(draft, options).variants?.map(v => v.id)).toEqual(['low', 'medium', 'high'])
  })

  it('does not invent variants when an empty effort list is explicitly advertised', () => {
    const [draft] = discoverModelDrafts([{
      ...card, capabilities: { ...card.capabilities, reasoning_efforts: [] },
    }], options)
    expect(mapToDiscoveredV2Model(draft, options).variants).toEqual([])
  })

  it.each([undefined, null, [], 'image', { image: 'true', tools: 'false' }])('ignores malformed capability flags: %j', (capabilities) => {
    const [draft] = discoverModelDrafts([{ id: 'plain-model', capabilities }], options)
    expect(mapToV1Model(draft)).not.toHaveProperty('tool_call')
    expect(mapToDiscoveredV2Model(draft, options).capabilities).toEqual({
      tools: true, input: ['text'], output: ['text'],
    })
  })
})
