import 'dotenv/config';
import express from 'express';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI } from '@google/genai';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.PORT || 3000);
const isProd = process.env.NODE_ENV === 'production';

const DEFAULT_MODEL = 'gemini-helium';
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
    : 500;
  return { status, message: rawMsg };
}

function extractJsonObject(text: string): Record<string, unknown> {
  const clean = String(text || '').replace(/```json|```/gi, '').trim();
  const match = clean.match(/\{[\s\S]*\}/);
  if (!match) throw new Error('Model returned an incomplete JSON response.');
  try {
    return JSON.parse(match[0]) as Record<string, unknown>;
  } catch {
    return JSON.parse(match[0].replace(/,\s*([}\]])/g, '$1')) as Record<string, unknown>;
  }
}

async function runWithRetry<T>(fn: () => Promise<T>, retries = 2): Promise<T> {
  let lastErr: unknown;
  for (let i = 0; i <= retries; i++) {
    try {
      return await fn();
    } catch (err) {
      lastErr = err;
      const { status, message } = getErrInfo(err);
      const retryable = status === 429 || status === 503 || status === 502 || /timeout|overload|unavailable/i.test(message);
      if (!retryable || i === retries) throw err;
      await new Promise((r) => setTimeout(r, 1200 * (i + 1)));
    }
  }
  throw lastErr;
}

const app = express();
app.use(express.json({ limit: '20mb' }));

app.get('/api/health', (_req, res) => {
  res.json({ ok: true, aiReady: Boolean(getGeminiClient()) });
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

    const params: Record<string, unknown> = {
      model: DEFAULT_MODEL,
      input,
      store: false,
    };
    if (jsonMode && !useSearch) {
      params.response_format = { type: 'text', mime_type: 'application/json' };
    }
    if (useSearch) {
      params.tools = [{ type: 'google_search' }];
    }

    const interaction = await runWithRetry(() =>
      ai.interactions.create(params as unknown as Parameters<GoogleGenAI['interactions']['create']>[0])
    );
    const outText = String((interaction as { output_text?: string }).output_text || '').trim();
    if (!outText) {
      res.status(502).json({ error: 'Empty response from Gemini model.' });
      return;
    }
    res.json({ text: outText, model: DEFAULT_MODEL });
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
    platform === 'adobe' ? 'Adobe Stock weights the first 10 keywords highest and prefers concise titles under 70 characters.' : '',
    mediaType ? `Media type: ${mediaType}.` : `Detect asset type from pixels (${isVideo ? 'video' : fileExt || 'image'}).`,
    singleWord ? 'Every keyword must be a single lowercase word (no spaces).' : '',
    negTitle ? `Never use these words in the title: ${negTitle}.` : '',
    negKw ? `Never use these keywords: ${negKw}.` : '',
    aiGenerated ? 'This asset is AI generated; do not claim it is a real documentary photograph.' : '',
    customInstruction ? `Contributor instruction: ${customInstruction}` : '',
    avoidTitles.length ? `Batch uniqueness — avoid reusing or imitating these titles: ${avoidTitles.join(' | ')}` : '',
    existing ? `Quality optimization pass — refine this draft for accuracy and uniqueness: Title="${String(existing.title || '')}", Desc="${String(existing.description || '')}", Keywords="${String(existing.keywords || '')}".` : '',
  ].filter(Boolean).join(' ');

  const prompt = `You are a senior stock-content metadata editor writing accurate, compliant metadata for ${platform}.
STRICT ANTI-HALLUCINATION RULES:
1. Identify ONLY what is literally visible: subject, action, objects, scene, background, dominant colors, composition, orientation, and commercial context.
2. NEVER invent specific species, breeds, plant varieties, cities, countries, landmarks, brands, logos, celebrity names, dates, or exact ages unless unmistakably visible. Set "species_confidence" to "high", "low", or "none". If "low", DO NOT name the species/breed in title, description, or keywords.
3. Put ambiguous attributes in "uncertain_attributes" and NEVER include them in title, alt_titles, description, alt_descriptions, or keywords.
Return ONLY one valid JSON object with these exact keys:
{"analysis":{"subject":"","action":"","objects":[""],"scene":"","background":"","colors":[""],"composition":"","orientation":"","species_confidence":"none","commercial_context":""},"confirmed_facts":[""],"uncertain_attributes":[""],"observed_subjects":[""],"subject":"","concepts":[""],"title":"","alt_titles":["","",""],"description":"","alt_descriptions":["","",""],"keywords":[""],"category":""}
TITLE & ALT_TITLES: max ${titleLimit} ${titleUnit}. Provide 3 genuinely distinct natural descriptive English titles in alt_titles. Put the strongest in title. No filler words, no "Photo of"/"Image of", no brands/trademarks, no final period.
DESCRIPTION & ALT_DESCRIPTIONS: max ${descLimit} ${descUnit}. Natural professional English with 3 varied descriptions in alt_descriptions. No generic AI phrases, no copying title verbatim.
KEYWORDS: return up to ${kwLimit} relevant unique lowercase keywords. Rank the 10 most important keywords FIRST. Never pad with irrelevant words. No duplicates or singular/plural pairs, no spam words, no brands/trademarks.
CATEGORY: exactly one of ${STOCK_CATEGORIES.join(', ')}.
${extra}`;

  try {
    const interaction = await runWithRetry(() =>
      ai.interactions.create({
        model: DEFAULT_MODEL,
        input: [
          { type: 'image', mime_type: imageMimeType, data: imageBase64 },
          { type: 'text', text: prompt },
        ],
        response_format: { type: 'text', mime_type: 'application/json' },
        store: false,
      })
    );
    const outText = String(interaction.output_text || '').trim();
    const parsed = extractJsonObject(outText);
    res.json(parsed);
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
    const interaction = await runWithRetry(() =>
      ai.interactions.create({
        model: DEFAULT_MODEL,
        input: [
          { type: 'image', mime_type: String(imageMimeType || 'image/jpeg'), data: String(imageBase64) },
          { type: 'text', text: prompt },
        ],
        response_format: { type: 'text', mime_type: 'application/json' },
        store: false,
      })
    );
    const parsed = extractJsonObject(String(interaction.output_text || ''));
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
    const interaction = await runWithRetry(() =>
      ai.interactions.create({
        model: DEFAULT_MODEL,
        input: prompt,
        response_format: { type: 'text', mime_type: 'application/json' },
        store: false,
      })
    );
    const parsed = extractJsonObject(String(interaction.output_text || ''));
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
