type FigureProps = {
  src: string;
  alt: string;
  width: number;
  height: number;
  caption?: string;
};

export function Figure({ src, alt, width, height, caption }: FigureProps) {
  return (
    <figure className="not-prose my-8">
      <div className="overflow-hidden rounded-xl border border-fd-border bg-fd-card p-2 shadow-sm sm:p-3">
        <img
          src={src}
          alt={alt}
          width={width}
          height={height}
          loading="lazy"
          decoding="async"
          className="block h-auto w-full rounded-lg"
        />
      </div>
      <figcaption className="mt-3 px-1 text-sm text-pretty text-fd-muted-foreground">
        {caption ?? alt}
      </figcaption>
    </figure>
  );
}
