export type Modality = 'afm_height' | 'pfm_amplitude' | 'topography' | 'kpfm' | 'haadf_stem';
export type MaskType = 'scan_lines' | 'random_lines' | 'large_region' | 'small_holes' | 'dropped_pixels' | 'early_stop' | 'custom';
export type MapName = 'masked_image' | 'mean_image' | 'std_image' | 'mask_image' | 'abs_error_image';
export type ImageInput = string | Blob | Array<number | null> | (number | null)[][];
export type MaskParams = {
  fraction?: number; percentage?: number; percent?: number; porcentaje?: number;
  seed?: number; width?: number; height?: number; x?: number; y?: number;
  radius?: number; line_width?: number; gap_width?: number;
};
export interface Sample {
  id:string; modality:Modality; name:string; thumbnail:string; synthetic:false; dataset:string; mask_kind:string; mask_type:Exclude<MaskType,'custom'>; missing_fraction:number;
}
export interface Catalog {
  samples:Record<Modality,Sample[]>; total:number; synthetic:false; collection:'official';
  width:256; height:256; mask_types:MaskType[];
}
export interface Metrics {
  rmse:number|null; rmse_normalized:number|null; ssim:number|null; nll:number|null;
  coverage_1sigma:number|null; coverage_2sigma:number|null; error_std_corr:number|null;
}
export interface CurvePoint {sigma:number;expected:number;observed:number;}
export type PredictionInput = ({sample_id:string;image?:never}|{image:ImageInput;sample_id?:never}) & {
  mask_type?:MaskType; mask_params?:MaskParams; mask?:ImageInput;
  modality?:Modality; has_ground_truth?:boolean; ground_truth?:ImageInput;
  format?:'matrix'|'base64'|'both'; method?:'local'|'structured';
};
export interface Prediction<T=string> {
  sample_id:string|null; modality:Modality|null; synthetic:false|null; dataset?:string; mask_kind?:string;
  width:256;height:256;method:'local'|'structured'|'hybrid';gemini_model:string|null;
  mask_type:MaskType;mask_params:MaskParams;missing:number;missing_fraction:number;
  has_ground_truth:boolean;calibrated:boolean;format:'base64'|'matrix'|'both';
  strategy?:{kind:'local'|'fourier'|'blend'|'cutoff'|'flat';fourier_weight?:number;fourier_stage?:number;orient?:string;model?:string}|null;
  calibration:{method:string;factor:number;samples:number;trials:number;applied:boolean}|null;
  matrices?:Partial<Record<MapName,number[][]>>;
  mime_type:'image/png'|null;
  masked_image:T;mean_image:T;std_image:T;mask_image:T;abs_error_image?:T;
  min:number;max:number;
  scales:Partial<Record<MapName,{min:number;max:number}>>;
  metrics:Metrics; calibration_curve:CurvePoint[]; sigma_floor:number|null;
}
export interface Summary {
  metrics:Metrics; valid_counts:Record<keyof Metrics,number>; calibration_curve:CurvePoint[];
}
export interface BenchmarkGroup extends Summary {
  modality:Modality; mask_type:Exclude<MaskType,'custom'>; count:number; masked_pixels_per_image:number;
}
export interface Benchmark extends Summary {
  method:'local'; synthetic:false; validation:'observed_holdout'; generated_at:string; mask_params:MaskParams;
  sample_count:number; case_count:number; groups:BenchmarkGroup[]; aggregation:Record<string,string>;
}
export interface MicroRestore {
  samples(signal?:AbortSignal):Promise<Catalog>;
  cases(query?:{order?:'best'|'worst';limit?:number;modality?:Modality;mask_type?:Exclude<MaskType,'custom'>}, signal?:AbortSignal):Promise<{validation:'observed_holdout';total:number;cases:Array<Prediction<string>&{rank:number;held_pixels:number}>}>;
  benchmark(signal?:AbortSignal):Promise<Benchmark>;
  predict(input:PredictionInput & {format:'matrix'},signal?:AbortSignal):Promise<Prediction<number[][]>>;
  predict(input:PredictionInput & {format?:'base64'|'both'},signal?:AbortSignal):Promise<Prediction<string>>;
  predict(input:PredictionInput|FormData,signal?:AbortSignal):Promise<Prediction<string|number[][]>>;
}
export function createMicroRestore(baseUrl?:string):MicroRestore;
export function pngSrc(value:string):string;
export function pngSrc(value:null|undefined|string):string|null;
