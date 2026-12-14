import { createGetUrl } from 'fumadocs-core/source';

export const appName = 'HydraBrain';
export const docsRoute = '/docs';
export const docsImageRoute = '/og/docs';
export const studioUrl = 'https://hydrabrain-studio.kartik-labhshetwar.workers.dev';

export const gitConfig = {
  user: 'KartikLabhshetwar',
  repo: 'hydra-brain',
  branch: 'main',
};

const getImageUrl = createGetUrl(docsImageRoute);

export function getPageImageUrl(page: { slugs: string[]; locale?: string }) {
  const segments = [...page.slugs, 'image.png'];
  return { segments, url: getImageUrl(segments, page.locale) };
}
