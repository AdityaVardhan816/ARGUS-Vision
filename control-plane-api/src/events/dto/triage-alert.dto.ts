import { ApiProperty, ApiPropertyOptional } from '@nestjs/swagger';
import { IsIn, IsOptional, IsString } from 'class-validator';
import { TriageStatus } from '@/common/types';

export class TriageAlertDto {
  @ApiProperty({ enum: ['ACKNOWLEDGED', 'ESCALATED', 'DISMISSED'] })
  @IsIn(['ACKNOWLEDGED', 'ESCALATED', 'DISMISSED'])
  action!: Exclude<TriageStatus, 'OPEN'>;

  @ApiPropertyOptional()
  @IsOptional()
  @IsString()
  operator_note?: string;
}
