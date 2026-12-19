import 'dotenv/config';
import express from 'express';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI } from '@google/genai';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.PORT || 3000);
const isProd = process.env.NODE_ENV === 'production';

const DEFAULT_MODEL = 'gemini-3.5-flash-lite';
const FALLBACK_MODEL = 'gemini-helium';
const IMAGE_MODEL = 'gemini-3.1-flash-lite-image';

const STOCK_CATEGORIES = [
  'Animals', 'Buildings and Architecture', 'Business', 'Drinks', 'The Environment',
  'States of Mind', 'Food', 'Graphic Resources', 'Hobbies and Leisure', 'Industry',
  'Landscape', 'Lifestyle', 'People', 'Plants and Flowers', 'Culture and Religion',
  'Science', 'Social Issues', 'Sports', 'Technology', 'Transport', 'Travel',
];

function getGeminiClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') return null;
  return new GoogleGenAI({
    apiKey,
    httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
  });
}

function getErrInfo(err: unknown): { status: number; message: string } {
  const e = err as { status?: number; code?: number; message?: string } | null;
  const rawMsg = String(e?.message || 'Gemini API request failed.');
  const status = typeof e?.status === 'number' && e.status >= 400 && e.status < 600
    ? e.status
    : /429|RESOURCE_EXHAUSTED|quota|rate/i.test(rawMsg) ? 429
    : /403|PERMISSION_DENIED/i.test(rawMsg) ? 403
    : /401|API_KEY_INVALID|invalid api key/i.test(rawMsg) ? 401
    : /404|NOT_FOUND/i.test(rawMsg) ? 404
    : /timeout/i.test(rawMsg) ? 504
    : 500;
  return { status, message: rawMsg };
}

function extractJsonObject(text: string): Record<string, unknown> {
  const clean = String(text || '').replace(/```json|```/gi, '').trim();
  const parsedDirect = (() => {
    try { return JSON.parse(clean); } catch { return null; }
  })();
  if (parsedDirect && typeof parsedDirect === 'object' && !Array.isArray(parsedDirect)) {
    return parsedDirect as Record<string, unknown>;
  }
  const match = clean.match(/\{[\s\S]*\}/);
  if (!match) throw new Error('Model returned an incomplete JSON response.');
  try {
    const obj = JSON.parse(match[0]);
    if (obj && typeof obj === 'object' && !Array.isArray(obj)) return obj as Record<string, unknown>;
  } catch {
    const obj = JSON.parse(match[0].replace(/,\s*([}\]])/g, '$1'));
    if (obj && typeof obj === 'object' && !Array.isArray(obj)) return obj as Record<string, unknown>;
  }
  throw new Error('Model returned an invalid JSON object.');
}

async function withTimeout<T>(promise: Promise<T>, ms: number): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([
      promise,
      new Promise<never>((_, reject) => {
        timer = setTimeout(() => reject(new Error(`AI request timeout after ${Math.round(ms / 1000)}s`)), ms);
      }),
    ]);
  } finally {
    if (timer) clearTimeout(timer);
  }
}

async function createWithFallback(
  ai: GoogleGenAI,
  buildParams: (model: string) => Record<string, unknown>,
  validate?: (text: string) => boolean,
  timeoutMs = 22000
): Promise<{ text: string; model: string }> {
  const models = [DEFAULT_MODEL, FALLBACK_MODEL];
  let lastErr: unknown = new Error('No AI model succeeded.');
  for (const model of models) {
    try {
      const interaction = await withTimeout(
        ai.interactions.create(buildParams(model) as unknown as Parameters<GoogleGenAI['interactions']['create']>[0]),
        timeoutMs
      );
      const outText = String((interaction as { output_text?: string }).output_text || '').trim();
      if (!outText) throw new Error('Empty response from Gemini model.');
      if (validate && !validate(outText)) throw new Error('Model response failed validation.');
      return { text: outText, model };
    } catch (err) {
      lastErr = err;
    }
  }
  throw lastErr;
}

const app = express();
app.use(express.json({ limit: '20mb' }));

app.get('/api/health', (_req, res) => {
  res.json({ ok: true, aiReady: Boolean(getGeminiClient()), model: DEFAULT_MODEL });
});

app.post('/api/ai/generate', async (req, res) => {
  const ai = getGeminiClient();
  if (!ai) {
    res.status(503).json({ error: 'Server Gemini API key is not configured.' });
    return;
  }
  const { prompt, imageBase64, imageMimeType, jsonMode, useSearch } = req.body ?? {};
  const promptText = String(prompt || '').trim();
  if (!promptText) {
    res.status(400).json({ error: 'Prompt is required.' });
    return;
  }
  try {
    const input = imageBase64
      ? [
          {
            type: 'image' as const,
            mime_type: String(imageMimeType || 'image/jpeg'),
            data: String(imageBase64),
          },
          { type: 'text' as const, text: promptText },
        ]
      : promptText;

    const { text, model } = await createWithFallback(ai, (m) => {
      const params: Record<string, unknown> = {
        model: m,
        input,
        generation_config: { thinking_level: 'minimal' },
        store: false,
      };
      if (jsonMode && !useSearch) {
        params.response_format = { type: 'text', mime_type: 'application/json' };
      }
      if (useSearch) {
        params.tools = [{ type: 'google_search' }];
      }
      return params;
    }, undefined, useSearch ? 25000 : 20000);

    res.json({ text, model });
  } catch (err) {
    const info = getErrInfo(err);
    res.status(info.status).json({ error: info.message });
  }
});

app.post('/api/ai/metadata', async (req, res) => {
  const ai = getGeminiClient();
  if (!ai) {
    res.status(503).json({ error: 'Server Gemini API key is not configured.' });
    return;
  }
  const b = req.body ?? {};
  const imageBase64 = String(b.imageBase64 || '').trim();
  if (!imageBase64) {
    res.status(400).json({ error: 'imageBase64 is required.' });
    return;
  }
  const imageMimeType = String(b.imageMimeType || 'image/jpeg');
  const platform = String(b.platform || 'adobe');
  const titleLimit = Math.max(10, Math.min(250, Number(b.titleLimit) || 100));
  const titleUnit = b.titleUnit === 'words' ? 'words' : 'chars';
  const kwLimit = Math.max(5, Math.min(50, Number(b.kwLimit) || 30));
  const descLimit = Math.max(20, Math.min(1000, Number(b.descLimit) || 200));
  const descUnit = b.descUnit === 'words' ? 'words' : 'chars';
  const mediaType = String(b.mediaType || '').trim();
  const fileExt = String(b.fileExt || '').trim();
  const isVideo = Boolean(b.isVideo);
  const singleWord = Boolean(b.singleWord);
  const aiGenerated = Boolean(b.aiGenerated);
  const negTitle = String(b.negativeTitleWords || '').trim();
  const negKw = String(b.negativeKeywords || '').trim();
  const customInstruction = String(b.customInstruction || '').trim();
  const avoidTitles = Array.isArray(b.avoidTitles)
    ? b.avoidTitles.map((v: unknown) => String(v || '').trim()).filter(Boolean).slice(-28)
    : [];
  const existing = b.existingMeta && typeof b.existingMeta === 'object' ? b.existingMeta : null;

  const extra = [
    platform === 'adobe' ? 'Adobe Stock: put top 10 highest buyer-search keywords FIRST; keep title natural & concise (<=70 chars ideal).' : '',
    platform === 'shutterstock' ? 'Shutterstock: write descriptive natural sentence title; rank high-value buyer keywords first.' : '',
    platform === 'freepik' ? 'Freepik: include truthful asset format/style terms (vector, icon, isolated, mockup, background) only when literally true.' : '',
    platform === 'vecteezy' ? 'Vecteezy: clear commercial buyer keywords matching exact visible style and subject.' : '',
    platform === 'pond5' ? 'Pond5: highlight literal action, camera angle, framing, and mood for video/stock buyers.' : '',
    mediaType ? `Format: ${mediaType}.` : `Detect format (${isVideo ? 'video' : fileExt || 'image'}).`,
    singleWord ? 'Every keyword must be ONE single lowercase word (no spaces).' : '',
    negTitle ? `Forbidden in title: ${negTitle}.` : '',
    negKw ? `Forbidden keywords: ${negKw}.` : '',
    aiGenerated ? 'AI-generated asset (never describe as documentary photo).' : '',
    customInstruction ? `User note: ${customInstruction}` : '',
    avoidTitles.length ? `Do not reuse titles: ${avoidTitles.slice(-12).join(' | ')}` : '',
    existing ? `Refine draft: "${String(existing.title || '')}" | "${String(existing.description || '')}".` : '',
  ].filter(Boolean).join(' ');

  const prompt = `Senior stock SEO metadata editor for ${platform}. Return ONLY valid JSON:
{"subject":"","action":"","objects":[""],"background":"","colors":[""],"composition":"","orientation":"","species_confidence":"none","commercial_context":"","confirmed_facts":[""],"uncertain_attributes":[""],"title":"","alt_titles":["","",""],"description":"","alt_descriptions":["",""],"keywords":[""],"category":""}
QUALITY RULES (aim for 100% factual accuracy & buyer-search usefulness):
1. LITERAL FACTS ONLY: Never invent species, breeds, plant varieties, cities, countries, landmarks, brands, logos, celebrity names, or dates. If species is uncertain, set species_confidence="low" and omit it from title/description/keywords. Put guesses ONLY in uncertain_attributes.
2. TITLE & 3 DISTINCT ALT_TITLES: max ${titleLimit} ${titleUnit}. Accurate, natural English phrase describing exact subject + action/style + setting/background. Zero opener fluff ("Photo of", "Image of", "Illustration of"), zero hype words ("beautiful", "amazing", "stunning", "4k", "hd", "best"), zero comma-stuffing, zero brands, zero trailing period.
3. DESCRIPTION & 2 VARIED ALT_DESCRIPTIONS: max ${descLimit} ${descUnit}. Clear, factual, natural English sentence(s) adding useful detail beyond the title (subject, composition/framing, lighting/dominant colors, background, and 1 realistic commercial use like banner, presentation, editorial layout, or web design). Never repeat the title verbatim. Zero AI cliches ("elevate", "captivating", "seamless blend", "a testament to", "ultra-detailed").
4. HIGH-SEO-VALUE KEYWORDS: return up to ${kwLimit} unique lowercase terms that REAL STOCK BUYERS actually search.
   - Positions 1–10 (highest weight): exact main subject, specific action/state, truthful medium/style (e.g. flat vector, photo, 3d render, isolated icon), core visible object, and main setting/background.
   - Remaining positions: literal composition/angle (close up, top view, copy space, horizontal, vertical), dominant visible colors, lighting/mood, and truthful practical buyer-intent concepts (only if directly supported by the image).
   - FORBIDDEN: duplicates, singular/plural pairs (e.g. both "flower" and "flowers"), weak filler ("image", "photo", "picture", "nice", "good", "stock", "royalty free", "wallpaper", "high quality", "hd", "4k", "8k"), brands/trademarks, and unrelated padding.
5. CATEGORY: exactly one of ${STOCK_CATEGORIES.join(', ')}.
${extra}`;

  try {
    const { text: outText, model: usedModel } = await createWithFallback(
      ai,
      (m) => ({
        model: m,
        input: [
          { type: 'image', mime_type: imageMimeType, data: imageBase64 },
          { type: 'text', text: prompt },
        ],
        response_format: { type: 'text', mime_type: 'application/json' },
        generation_config: { thinking_level: 'minimal' },
        store: false,
      }),
      (txt) => {
        try {
          const p = extractJsonObject(txt);
          return Boolean(p.title || (Array.isArray(p.keywords) && p.keywords.length > 0));
        } catch {
          return false;
        }
      },
      22000
    );
    const raw = extractJsonObject(outText);
    const str = (v: unknown) => String(v || '').trim();
    const arr = (v: unknown) => Array.isArray(v) ? v.map((x) => str(x)).filter(Boolean) : [];
    const WEAK = new Set([
      'image', 'images', 'photo', 'photos', 'picture', 'pictures', 'photography', 'pic',
      'nice', 'beautiful', 'amazing', 'awesome', 'stunning', 'gorgeous', 'perfect', 'cool',
      'best', 'top', 'good', 'great', 'high quality', 'high resolution', 'ultra realistic',
      'photorealistic', 'hyperrealistic', 'ultra detailed', 'masterpiece', 'award winning',
      'hd', '4k', '8k', 'uhd', 'wallpaper', 'wallpapers', 'stock', 'stock photo', 'stock image',
      'royalty free', 'copyright free', 'no watermark', 'midjourney', 'stable diffusion', 'ai art',
      'cgi', 'octane render', 'best quality', 'thing', 'stuff', 'element', 'object', 'view',
      'concept', 'concepts', 'idea', 'ideas', 'visual', 'visuals', 'background image', 'shot',
      'scene', 'pics', 'detailed', 'very', 'pretty', 'cute', 'lovely', 'wonderful', 'fantastic',
      'epic', 'trending', 'popular', 'viral', 'hq', 'ultra', 'super', 'hd photo', '4k image', 'free',
    ]);
    const negKwSet = new Set(negKw.toLowerCase().split(',').map((s) => s.trim()).filter(Boolean));
    const negTitleList = negTitle.split(',').map((s) => s.trim()).filter(Boolean);
    const stemOf = (w: string) => {
      const s = w.toLowerCase().trim();
      if (s.length <= 3) return s;
      if (s.endsWith('ies') && s.length > 4) return s.slice(0, -3) + 'y';
      if (/(?:ches|shes|xes|zes|sses)$/.test(s)) return s.slice(0, -2);
      if (s.endsWith('s') && !s.endsWith('ss') && !s.endsWith('us') && !s.endsWith('is')) return s.slice(0, -1);
      return s;
    };
    const trimToLimit = (text: string, limit: number, unit: 'words' | 'chars') => {
      const clean = text.replace(/\s+/g, ' ').trim();
      if (!clean) return '';
      if (unit === 'words') {
        const ws = clean.split(' ');
        return ws.length <= limit ? clean : ws.slice(0, limit).join(' ').replace(/[,;:\s]+$/, '');
      }
      if (clean.length <= limit) return clean;
      const cut = clean.slice(0, limit);
      const sp = cut.lastIndexOf(' ');
      return (sp > limit * 0.6 ? cut.slice(0, sp) : cut).replace(/[,;:\s]+$/, '');
    };
    const cleanOneTitle = (t: string) => {
      let s = str(t)
        .replace(/^["'\s]+|["'\s.]+$/g, '')
        .replace(/^(?:a|an|the)\s+(?:stock\s+)?(?:photo|image|picture|illustration|vector|render)\s+(?:of|showing|featuring)\s+/i, '')
        .replace(/^(?:stunning|breathtaking|amazing|gorgeous|beautiful|ultra-?detailed|masterpiece)\s+/i, '');
      for (const nw of negTitleList) {
        const rx = new RegExp('\\b' + nw.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '\\b', 'gi');
        s = s.replace(rx, '');
      }
      const lim = titleUnit === 'words' ? titleLimit : (platform === 'adobe' ? Math.min(titleLimit, 70) : titleLimit);
      s = trimToLimit(s.replace(/\s+/g, ' ').replace(/[,;:\s]+$/, ''), lim, titleUnit);
      return s ? s.charAt(0).toUpperCase() + s.slice(1) : '';
    };
    const cleanOneDesc = (d: string, titleRef: string) => {
      let s = str(d)
        .replace(/\b(?:elevate your project|captivating visual|seamless blend|a testament to|ultra-detailed|breathtaking visual|stunning image|masterpiece)\b/gi, '')
        .replace(/\s+/g, ' ')
        .trim();
      if (titleRef && s.toLowerCase().replace(/[^a-z0-9]/g, '') === titleRef.toLowerCase().replace(/[^a-z0-9]/g, '')) {
        s = '';
      }
      if (descUnit === 'chars' && s.length > descLimit) {
        const within = s.slice(0, descLimit);
        const lastSent = Math.max(within.lastIndexOf('. '), within.lastIndexOf('! '), within.lastIndexOf('? '));
        const endsWithSent = /[.!?]$/.test(within) ? within.length : -1;
        if (endsWithSent >= descLimit * 0.45) {
          s = within.trim();
        } else if (lastSent >= descLimit * 0.45) {
          s = within.slice(0, lastSent + 1).trim();
        } else {
          s = trimToLimit(s, descLimit, descUnit)
            .replace(/\s+\b(?:and|or|for|with|of|in|on|at|to|by|the|a|an|such|as|featuring|showing|including)\b$/i, '')
            .replace(/[,;:\s]+$/, '');
        }
      } else {
        s = trimToLimit(s, descLimit, descUnit);
      }
      if (s && !/[.!?]$/.test(s)) s += '.';
      return s;
    };

    const title = cleanOneTitle(str(raw.title));
    const desc = cleanOneDesc(str(raw.description), title);
    const subject = str(raw.subject);
    const objects = arr(raw.objects);
    const colors = arr(raw.colors);
    const uncertain = arr(raw.uncertain_attributes);
    const uncertainSet = new Set(uncertain.flatMap((u) => u.toLowerCase().split(/\W+/)).filter((t) => t.length >= 4));

    const coreText = [subject, title, str(raw.action), ...objects, str(raw.background)].join(' ').toLowerCase();
    const coreTokens = new Set(coreText.split(/[^a-z0-9]+/).filter((t) => t.length >= 3).map(stemOf));

    const seenExact = new Set<string>();
    const seenStem = new Set<string>();
    const cleanedKws: string[] = [];
    for (const k of arr(raw.keywords)) {
      const kw = k.toLowerCase().replace(/["'.,;:!?()[\]{}]+/g, '').replace(/\s+/g, ' ').trim();
      if (!kw || kw.length < 2) continue;
      if (singleWord && kw.includes(' ')) {
        for (const part of kw.split(' ')) {
          if (part.length < 2 || WEAK.has(part) || negKwSet.has(part) || uncertainSet.has(part)) continue;
          const st = stemOf(part);
          if (seenExact.has(part) || seenStem.has(st)) continue;
          seenExact.add(part); seenStem.add(st);
          cleanedKws.push(part);
        }
        continue;
      }
      if (WEAK.has(kw) || negKwSet.has(kw)) continue;
      const toks = kw.split(' ').filter(Boolean);
      if (toks.some((tk) => uncertainSet.has(tk))) continue;
      const stKey = toks.map(stemOf).join(' ');
      if (seenExact.has(kw) || seenStem.has(stKey)) continue;
      seenExact.add(kw);
      seenStem.add(stKey);
      cleanedKws.push(kw);
    }
    const scored = cleanedKws.map((kw, idx) => {
      const toks = kw.split(' ').map(stemOf);
      const hits = toks.reduce((sum, tk) => sum + (coreTokens.has(tk) ? 1 : 0), 0);
      return { kw, idx, score: hits * 10 - (idx < 10 ? 0 : 1) };
    });
    scored.sort((a, b) => (b.score !== a.score ? b.score - a.score : a.idx - b.idx));
    const kw = scored.map((s) => s.kw).slice(0, kwLimit);

    const existingAnalysis = raw.analysis && typeof raw.analysis === 'object' ? (raw.analysis as Record<string, unknown>) : {};
    const altTitles = [...new Set(arr(raw.alt_titles).map(cleanOneTitle).filter((t) => t && t.toLowerCase() !== title.toLowerCase()))].slice(0, 3);
    const altDescs = [...new Set(arr(raw.alt_descriptions).map((d) => cleanOneDesc(d, title)).filter((d) => d && d.toLowerCase() !== desc.toLowerCase()))].slice(0, 3);
    const normalized = {
      ...raw,
      subject,
      title: title || altTitles[0] || '',
      description: desc || altDescs[0] || '',
      alt_titles: altTitles,
      alt_descriptions: altDescs,
      confirmed_facts: arr(raw.confirmed_facts),
      uncertain_attributes: uncertain,
      observed_subjects: arr(raw.observed_subjects).length ? arr(raw.observed_subjects) : [subject, ...objects.slice(0, 4)].filter(Boolean),
      concepts: arr(raw.concepts).length ? arr(raw.concepts) : kw.slice(0, 6),
      keywords: kw,
      category: str(raw.category),
      analysis: {
        subject: str(existingAnalysis.subject) || subject,
        action: str(existingAnalysis.action) || str(raw.action),
        objects: arr(existingAnalysis.objects).length ? arr(existingAnalysis.objects) : objects,
        scene: str(existingAnalysis.scene) || str(raw.scene) || str(raw.background),
        background: str(existingAnalysis.background) || str(raw.background),
        colors: arr(existingAnalysis.colors).length ? arr(existingAnalysis.colors) : colors,
        composition: str(existingAnalysis.composition) || str(raw.composition),
        orientation: str(existingAnalysis.orientation) || str(raw.orientation),
        species_confidence: str(existingAnalysis.species_confidence) || str(raw.species_confidence) || 'none',
        commercial_context: str(existingAnalysis.commercial_context) || str(raw.commercial_context),
      },
      model: usedModel,
    };
    res.json(normalized);
  } catch (err) {
    const info = getErrInfo(err);
    res.status(info.status).json({ error: info.message });
  }
});

app.post('/api/ai/detect-defects', async (req, res) => {
  const ai = getGeminiClient();
  if (!ai) {
    res.status(503).json({ error: 'Server Gemini API key is not configured.' });
    return;
  }
  const { imageBase64, imageMimeType, target } = req.body ?? {};
  if (!imageBase64) {
    res.status(400).json({ error: 'imageBase64 is required.' });
    return;
  }
  const prompt = `Inspect this image for unwanted defects (${String(target || 'all')}): gibberish AI text, watermarks, stray logos, or obvious visual artifacts. Return ONLY JSON: {"defects":[{"label":"short label","box":[ymin,xmin,ymax,xmax]}]} where box coordinates are normalized 0 to 1000. Return {"defects":[]} if clean.`;
  try {
    const { text: outText } = await createWithFallback(
      ai,
      (m) => ({
        model: m,
        input: [
          { type: 'image', mime_type: String(imageMimeType || 'image/jpeg'), data: String(imageBase64) },
          { type: 'text', text: prompt },
        ],
        response_format: { type: 'text', mime_type: 'application/json' },
        generation_config: { thinking_level: 'minimal' },
        store: false,
      }),
      undefined,
      20000
    );
    const parsed = extractJsonObject(outText);
    const defects = Array.isArray(parsed.defects) ? parsed.defects : [];
    res.json({ defects });
  } catch (err) {
    const info = getErrInfo(err);
    res.status(info.status).json({ error: info.message });
  }
});

app.post('/api/ai/seasonal-ideas', async (req, res) => {
  const ai = getGeminiClient();
  if (!ai) {
    res.status(503).json({ error: 'Server Gemini API key is not configured.' });
    return;
  }
  const { campaign, monthLabel, niche, mediaType } = req.body ?? {};
  const prompt = `Generate 4 practical commercial stock asset ideas for campaign "${String(campaign || 'Seasonal')}", month ${String(monthLabel || 'Upcoming')}, niche "${String(niche || 'Commercial')}", format "${String(mediaType || 'Isolated PNG')}". Return ONLY JSON: {"ideas":[{"title":"","concept":"","mediaType":"","prompt":"","keywords":["",""]}]}`;
  try {
    const { text: outText } = await createWithFallback(
      ai,
      (m) => ({
        model: m,
        input: prompt,
        response_format: { type: 'text', mime_type: 'application/json' },
        generation_config: { thinking_level: 'minimal' },
        store: false,
      }),
      undefined,
      20000
    );
    const parsed = extractJsonObject(outText);
    const ideas = Array.isArray(parsed.ideas) ? parsed.ideas : [];
    res.json({ ideas });
  } catch (err) {
    const info = getErrInfo(err);
    res.status(info.status).json({ error: info.message });
  }
});

app.post('/api/ai/generate-image', async (req, res) => {
  const ai = getGeminiClient();
  if (!ai) {
    res.status(503).json({ error: 'Server Gemini API key is not configured.' });
    return;
  }
  const { prompt, style, aspectRatio, negativePrompt, referenceImages } = req.body ?? {};
  const cleanPrompt = String(prompt || '').trim();
  if (!cleanPrompt) {
    res.status(400).json({ error: 'Prompt is required.' });
    return;
  }
  const fullPrompt = [
    cleanPrompt,
    style ? `Style: ${String(style)}.` : '',
    negativePrompt ? `Avoid: ${String(negativePrompt)}.` : '',
  ].filter(Boolean).join(' ');

  const allowedRatios = new Set(['1:1', '2:3', '3:2', '3:4', '4:3', '4:5', '5:4', '9:16', '16:9', '21:9']);
  const ratio = allowedRatios.has(String(aspectRatio)) ? String(aspectRatio) : '1:1';
  const refs = Array.isArray(referenceImages) ? referenceImages.slice(0, 3) : [];
  const input = refs.length
    ? [
        ...refs.map((r: { data?: string; mimeType?: string }) => ({
          type: 'image' as const,
          mime_type: String(r?.mimeType || 'image/png'),
          data: String(r?.data || ''),
        })).filter((r) => Boolean(r.data)),
        { type: 'text' as const, text: fullPrompt },
      ]
    : fullPrompt;

  try {
    const interaction = await ai.interactions.create({
      model: IMAGE_MODEL,
      input,
      response_format: { type: 'image', aspect_ratio: ratio },
      store: false,
    });
    const images: Array<{ data: string; mimeType: string }> = [];
    for (const step of interaction.steps ?? []) {
      if (step.type === 'model_output' && Array.isArray(step.content)) {
        for (const block of step.content) {
          if (block.type === 'image' && block.data) {
            images.push({ data: block.data, mimeType: block.mime_type || 'image/png' });
          }
        }
      }
    }
    if (!images.length && interaction.output_image?.data) {
      images.push({
        data: interaction.output_image.data,
        mimeType: interaction.output_image.mime_type || 'image/png',
      });
    }
    if (!images.length) {
      res.status(502).json({ error: 'No image returned by the model.' });
      return;
    }
    res.json({ images, model: IMAGE_MODEL });
  } catch (err) {
    const info = getErrInfo(err);
    const msg = info.status === 429 || info.status === 403
      ? 'Image generation requires a billing-enabled Gemini API key in Settings > Secrets.'
      : info.message;
    res.status(info.status).json({ error: msg });
  }
});

app.get('/api/adobe-track', async (req, res) => {
  const rawUrl = String(req.query.url || '').trim();
  let parsed: URL;
  try {
    parsed = new URL(rawUrl);
  } catch {
    res.status(400).json({ error: 'Invalid URL.' });
    return;
  }
  if (parsed.protocol !== 'https:' || !/(^|\.)adobe\.(com|ly)$/i.test(parsed.hostname)) {
    res.status(400).json({ error: 'Only Adobe Stock HTTPS URLs are allowed.' });
    return;
  }
  try {
    const r = await fetch(parsed.href, {
      headers: {
        'User-Agent': 'Mozilla/5.0 (compatible; MetaGenFAPro/1.0)',
        'Accept': 'text/html,application/xhtml+xml',
      },
      signal: AbortSignal.timeout(9000),
    });
    const html = await r.text();
    const blocked = !r.ok || html.length < 400 || /cf-browser-verification|Access Denied|akam-sw/i.test(html);
    if (blocked) {
      res.status(502).json({ ok: false, blocked: true });
      return;
    }
    const titleMatch = html.match(/<meta[^>]+property=["']og:title["'][^>]+content=["']([^"']+)["']/i);
    const descMatch = html.match(/<meta[^>]+property=["']og:description["'][^>]+content=["']([^"']+)["']/i);
    res.json({
      ok: true,
      url: parsed.href,
      title: titleMatch ? titleMatch[1].trim() : '',
      description: descMatch ? descMatch[1].trim() : '',
    });
  } catch {
    res.status(502).json({ ok: false, blocked: true });
  }
});

async function startServer() {
  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`MetaGen FA Pro server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
