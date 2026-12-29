import { ApiProperty, ApiPropertyOptional } from '@nestjs/swagger';
import { Type } from 'class-transformer';
import {
  IsArray,
  IsBoolean,
  IsIn,
  IsNumber,
  IsOptional,
  IsString,
  ValidateNested,
} from 'class-validator';
import { SeverityLevel } from '@/common/types';

export class GeoPointDto {
  @ApiProperty()
  @IsNumber()
  lat!: number;

  @ApiProperty()
  @IsNumber()
  lng!: number;

  @ApiProperty()
  @IsBoolean()
  in_restricted_zone!: boolean;
}

export class BoundingBoxDto {
  @ApiProperty()
  @IsNumber()
  x1!: number;

  @ApiProperty()
  @IsNumber()
  y1!: number;

  @ApiProperty()
  @IsNumber()
  x2!: number;

  @ApiProperty()
  @IsNumber()
  y2!: number;
}

export class TrackedDetectionDto {
  @ApiProperty()
  @IsNumber()
  track_id!: number;

  @ApiProperty()
  @IsString()
  label!: string;

  @ApiProperty()
  @IsString()
  attribute_label!: string;

  @ApiProperty()
  @IsNumber()
  confidence!: number;

  @ApiProperty()
  @IsNumber()
  attribute_confidence!: number;

  @ApiProperty({ type: BoundingBoxDto })
  @ValidateNested()
  @Type(() => BoundingBoxDto)
  bbox!: BoundingBoxDto;

  @ApiProperty({ type: [Number] })
  @IsArray()
  velocity_px_s!: [number, number];

  @ApiProperty({ type: GeoPointDto })
  @ValidateNested()
  @Type(() => GeoPointDto)
  geo!: GeoPointDto;

  @ApiProperty({ enum: ['INFO', 'MEDIUM', 'HIGH', 'CRITICAL'] })
  @IsIn(['INFO', 'MEDIUM', 'HIGH', 'CRITICAL'])
  severity!: SeverityLevel;
}

export class IngestDetectionDto {
  @ApiProperty()
  @IsString()
  event_id!: string;

  @ApiProperty()
  @IsString()
  camera_id!: string;

  @ApiProperty()
  @IsString()
  camera_name!: string;

  @ApiProperty()
  @IsString()
  sector!: string;

  @ApiProperty()
  @IsNumber()
  frame_index!: number;

  @ApiProperty()
  @IsString()
  timestamp_utc!: string;

  @ApiProperty()
  @IsNumber()
  inference_ms!: number;

  @ApiProperty()
  @IsNumber()
  detect_ms!: number;

  @ApiProperty()
  @IsNumber()
  classify_ms!: number;

  @ApiProperty()
  @IsNumber()
  track_ms!: number;

  @ApiProperty()
  @IsNumber()
  fps_estimate!: number;

  @ApiProperty()
  @IsNumber()
  blur_score!: number;

  @ApiProperty({ type: [TrackedDetectionDto] })
  @IsArray()
  @ValidateNested({ each: true })
  @Type(() => TrackedDetectionDto)
  detections!: TrackedDetectionDto[];

  @ApiProperty()
  @IsBoolean()
  alert_triggered!: boolean;

  @ApiPropertyOptional()
  @IsOptional()
  @IsString()
  alert_reason?: string | null;

  @ApiProperty({ enum: ['INFO', 'MEDIUM', 'HIGH', 'CRITICAL'] })
  @IsIn(['INFO', 'MEDIUM', 'HIGH', 'CRITICAL'])
  severity!: SeverityLevel;
}
