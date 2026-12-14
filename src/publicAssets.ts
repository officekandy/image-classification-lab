export function publicAssetUrl(path: string): string {
  const baseUrl = new URL(import.meta.env.BASE_URL, document.baseURI)
  return new URL(path.replace(/^\/+/, ''), baseUrl).href
}
