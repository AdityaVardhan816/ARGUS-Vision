import {
  Body,
  Controller,
  Get,
  MessageEvent,
  Param,
  Post,
  Query,
  Sse,
} from '@nestjs/common';
import { EventPattern, Payload } from '@nestjs/microservices';
import { ApiOperation, ApiTags } from '@nestjs/swagger';
import { Observable, map } from 'rxjs';
import { TriageStatus } from '@/common/types';
import { IngestDetectionDto } from '@/events/dto/ingest-detection.dto';
import { TriageAlertDto } from '@/events/dto/triage-alert.dto';
import { EventsService } from '@/events/events.service';

@ApiTags('events')
@Controller('events')
export class EventsController {
  constructor(private readonly eventsService: EventsService) {}

  @Post('ingest')
  @ApiOperation({ summary: 'Ingest a frame detection telemetry payload (HTTP bridge)' })
  ingestHttp(@Body() dto: IngestDetectionDto) {
    return this.eventsService.ingest(dto);
  }

  @EventPattern('argus.detections')
  handleKafkaDetection(@Payload() data: IngestDetectionDto) {
    return this.eventsService.ingest(data);
  }

  @EventPattern('argus.alerts')
  handleKafkaAlert(@Payload() data: IngestDetectionDto) {
    return this.eventsService.ingest(data);
  }

  @Get('latest')
  @ApiOperation({ summary: 'Latest telemetry frame per active camera' })
  getLatestByCamera() {
    return this.eventsService.getLatestByCamera();
  }

  @Get('recent')
  @ApiOperation({ summary: 'Recent frame inference events' })
  getRecent(@Query('limit') limit?: string) {
    return this.eventsService.getRecentEvents(limit ? Number(limit) : 40);
  }

  @Get('alerts')
  @ApiOperation({ summary: 'Operator alert queue filtered by triage status' })
  getAlerts(@Query('status') status?: TriageStatus) {
    return this.eventsService.getAlerts(status);
  }

  @Post('alerts/:alertId/triage')
  @ApiOperation({ summary: 'Operator-in-the-loop alert triage (ACK / ESCALATE / DISMISS)' })
  triageAlert(@Param('alertId') alertId: string, @Body() dto: TriageAlertDto) {
    return this.eventsService.triageAlert(alertId, dto.action, dto.operator_note);
  }

  @Get('stats')
  @ApiOperation({ summary: 'Aggregate telemetry counters and latency averages' })
  getStats() {
    return this.eventsService.getStats();
  }

  @Sse('stream')
  @ApiOperation({ summary: 'Live SSE telemetry & alert update stream' })
  stream(): Observable<MessageEvent> {
    return this.eventsService.stream$.pipe(
      map((envelope) => ({
        type: envelope.kind,
        data: envelope.payload,
      })),
    );
  }
}
