/** @type {import('next').NextConfig} */

// The configured Supabase project is allowed explicitly so the app also works
// against a local stack (`supabase start`, http://127.0.0.1:54321) or a custom
// domain; hosted projects are already covered by *.supabase.co.
const supabaseOrigin = (() => {
  try {
    return new URL(process.env.NEXT_PUBLIC_SUPABASE_URL ?? '').origin;
  } catch {
    return '';
  }
})();
const localSupabase = supabaseOrigin.startsWith('http://');
const supabaseSources = supabaseOrigin ? [supabaseOrigin] : [];
const supabaseSockets = supabaseOrigin ? [supabaseOrigin.replace(/^http/, 'ws')] : [];

const nextConfig = {
  images: {
    unoptimized: true,
  },
  async redirects() {
    return [
      { source: '/match-stats/:path*', destination: '/', permanent: true },
      { source: '/opponents', destination: '/', permanent: true },
      { source: '/overall-stats', destination: '/', permanent: true },
    ];
  },
  async headers() {
    return [
      // /api/* — also disable caching so signed URLs + user data never cache
      {
        // proxy-image is excluded: player photos are static and the route sets its own day-long cache.
        source: '/api/:path((?!proxy-image).*)',
        headers: [
          { key: 'Cache-Control', value: 'no-store, no-cache, must-revalidate, proxy-revalidate' },
          { key: 'Pragma', value: 'no-cache' },
          { key: 'X-Robots-Tag', value: 'noindex' },
        ],
      },
      {
        source: '/(.*)',
        headers: [
          { key: 'X-Frame-Options', value: 'DENY' },
          { key: 'X-Content-Type-Options', value: 'nosniff' },
          { key: 'Referrer-Policy', value: 'strict-origin-when-cross-origin' },
          { key: 'Permissions-Policy', value: 'camera=(), microphone=(), geolocation=()' },
          { key: 'X-DNS-Prefetch-Control', value: 'off' },
          // same-origin-allow-popups so the Google OAuth popup flow works while
          // still isolating tabs from arbitrary window.opener access.
          { key: 'Cross-Origin-Opener-Policy', value: 'same-origin-allow-popups' },
          { key: 'Cross-Origin-Resource-Policy', value: 'same-site' },
          {
            key: 'Strict-Transport-Security',
            value: 'max-age=63072000; includeSubDomains; preload',
          },
          {
            key: 'Content-Security-Policy',
            value: [
              "default-src 'self'",
              "script-src 'self' 'unsafe-inline' 'unsafe-eval'",
              "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com",
              // lh3/lh4/lh5.googleusercontent.com serves Google OAuth profile photos
              ["img-src 'self' data: blob: https://*.supabase.co https://*.googleusercontent.com", ...supabaseSources].join(' '),
              ["media-src 'self' blob: https://*.supabase.co", ...supabaseSources].join(' '),
              ["connect-src 'self' https://*.supabase.co https://*.supabase.in wss://*.supabase.co",
                ...supabaseSources, ...supabaseSockets].join(' '),
              "font-src 'self' data: https://fonts.gstatic.com",
              "frame-ancestors 'none'",
              "frame-src 'none'",
              "form-action 'self'",
              "base-uri 'self'",
              "object-src 'none'",
              // A local stack is plain http; upgrading its requests would break them.
              ...(localSupabase ? [] : ["upgrade-insecure-requests"]),
            ].join('; '),
          },
        ],
      },
    ];
  },
}

export default nextConfig
