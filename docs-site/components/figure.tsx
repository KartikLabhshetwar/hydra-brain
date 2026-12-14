type FigureProps = {
  src: string;
  alt: string;
  width: number;
  height: number;
  caption?: string;
};

export function Figure({ src, alt, width, height, caption }: FigureProps) {
  return (
    <figure className="not-prose my-10">
      <div className="overflow-hidden rounded-3xl border border-fd-border bg-fd-card p-3 sm:p-5">
        <img
          src={src}
          alt={alt}
          width={width}
          height={height}
          loading="lazy"
          decoding="async"
          className="block h-auto w-full rounded-2xl"
        />
      </div>
      <figcaption className="mt-4 px-2 text-sm leading-relaxed text-pretty text-fd-muted-foreground">
        {caption ?? alt}
      </figcaption>
    </figure>
  );
}
